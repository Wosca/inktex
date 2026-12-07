"""Unit tests for InkTeX v3 Diff-Focused Discriminative Beam Verifier (`v3.verifier_v3`)."""
from __future__ import annotations

import random

import torch

from v3.tokenizer_v3 import LatexTokenizerV3
from v3.verifier_v3 import (
    ROLE_DIFF_DEL_NEIGHBOR,
    ROLE_DIFF_INS,
    ROLE_DIFF_SUB,
    ROLE_REPEATED_DIFF,
    ROLE_SHARED,
    DiffBeamVerifierV3,
    DiffVerifierConfig,
    compute_group_diff_roles,
    compute_token_match_targets,
    compute_verifier_loss,
    generate_targeted_negatives,
    levenshtein_distance,
)


def _mini_tokenizer() -> LatexTokenizerV3:
    base = [
        "<PAD>", "<BOS_L2R>", "<BOS_R2L>", "<EOS>", "<UNK>",
        "a", "b", "c", "C", "x", "X", "l", "o", "g", "2", "z", "+", "-", "=", "(", ")", "{", "}", "^", "_",
        r"\log", r"\alpha", r"\sin", r"\sqrt",
    ]
    return LatexTokenizerV3(base)


def test_diff_roles_single_and_repeated_sub() -> None:
    # Single sub: [5, 6, 7] vs [5, 8, 7]
    roles = compute_group_diff_roles([[5, 6, 7], [5, 8, 7]], anchor_idx=0)
    assert roles[0] == [ROLE_SHARED, ROLE_DIFF_SUB, ROLE_SHARED]
    assert roles[1] == [ROLE_SHARED, ROLE_DIFF_SUB, ROLE_SHARED]

    # Repeated same sub: [7, 17, 7] vs [8, 17, 8]
    r_rep = compute_group_diff_roles([[7, 17, 7], [8, 17, 8]], anchor_idx=0)
    assert r_rep[0] == [ROLE_REPEATED_DIFF, ROLE_SHARED, ROLE_REPEATED_DIFF]
    assert r_rep[1] == [ROLE_REPEATED_DIFF, ROLE_SHARED, ROLE_REPEATED_DIFF]

    # Insertion / deletion neighbor tagging
    r_ins = compute_group_diff_roles([[5, 6, 7], [5, 9, 6, 7]], anchor_idx=0)
    assert r_ins[1][1] == ROLE_DIFF_INS
    assert ROLE_DIFF_DEL_NEIGHBOR in r_ins[0]


def test_token_match_targets_and_targeted_negatives() -> None:
    tok = _mini_tokenizer()
    gold = [tok.token_to_id[t] for t in [r"\log", "(", "c", "+", "c", ")"]]
    assert levenshtein_distance(gold, gold) == 0
    assert compute_token_match_targets(gold, gold) == [1.0] * len(gold)

    negs = generate_targeted_negatives(gold, tok, random.Random(7), num_negatives=4)
    assert len(negs) >= 2
    for n in negs:
        assert n != gold
        t_match = compute_token_match_targets(n, gold)
        assert len(t_match) == len(n)
        assert any(v == 0.0 for v in t_match)


def test_verifier_forward_backward_and_padded_slots() -> None:
    cfg = DiffVerifierConfig(vocab_size=32, d_in=64, d_model=48, num_heads=4, ffn_dim=96, num_layers=2, cross_cand_layers=(1,))
    frozen_emb = torch.randn(32, 64)
    ver = DiffBeamVerifierV3(cfg, frozen_decoder_emb=frozen_emb)
    ver.train()

    bsz, k_num, seq_len, ns, nv = 2, 4, 8, 6, 10
    mem_bi = torch.randn(bsz, ns + nv, 64)
    mask_bi = torch.zeros(bsz, ns + nv, dtype=torch.bool)
    mask_bi[1, ns - 2 : ns] = True
    stroke_mem = torch.randn(bsz, ns, 64)
    vision_mem = torch.randn(bsz, nv, 64)

    cand_ids = torch.randint(5, 28, (bsz, k_num, seq_len))
    cand_pad = torch.zeros(bsz, k_num, seq_len, dtype=torch.bool)
    cand_pad[:, :, -2:] = True
    cand_pad[1, 3, :] = True  # fully padded slot
    diff_roles = torch.randint(0, 5, (bsz, k_num, seq_len))
    cand_mask = torch.zeros(bsz, k_num, dtype=torch.bool)
    cand_mask[1, 3] = True
    anchor_idx = torch.tensor([0, 1])
    gold_idx = torch.tensor([2, 0])
    cand_eds = torch.tensor([[1.0, 2.0, 0.0, 1.0], [0.0, 1.0, 3.0, 0.0]])
    tok_targets = torch.randint(0, 2, (bsz, k_num, seq_len)).float()

    out = ver(
        mem_bi=mem_bi, mask_bi=mask_bi, stroke_mem=stroke_mem, vision_mem=vision_mem,
        cand_ids=cand_ids, cand_pad_mask=cand_pad, diff_roles=diff_roles,
        cand_mask=cand_mask, anchor_idx=anchor_idx,
    )
    assert out["scores"].shape == (bsz, k_num)
    assert out["aux_tok_logits"].shape == (bsz, k_num, seq_len)
    assert out["scores"][1, 3].item() < -1e8

    # Verify exact permutation equivariance in eval mode (zero anchor/slot shortcut!)
    ver.eval()
    perm = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        s_orig = ver(
            mem_bi=mem_bi, mask_bi=mask_bi, stroke_mem=stroke_mem, vision_mem=vision_mem,
            cand_ids=cand_ids, cand_pad_mask=cand_pad, diff_roles=diff_roles,
            cand_mask=cand_mask, anchor_idx=torch.zeros(bsz, dtype=torch.long),
        )["scores"]
        s_perm = ver(
            mem_bi=mem_bi, mask_bi=mask_bi, stroke_mem=stroke_mem, vision_mem=vision_mem,
            cand_ids=cand_ids[:, perm], cand_pad_mask=cand_pad[:, perm], diff_roles=diff_roles[:, perm],
            cand_mask=cand_mask[:, perm], anchor_idx=torch.zeros(bsz, dtype=torch.long),
        )["scores"]
    valid_perm = ~cand_mask[:, perm]
    assert torch.allclose(s_orig[:, perm][valid_perm], s_perm[valid_perm], atol=1e-5)
    ver.train()

    loss, metrics = compute_verifier_loss(
        out["scores"], out["aux_tok_logits"],
        gold_idx=gold_idx, cand_mask=cand_mask, cand_eds=cand_eds,
        diff_roles=diff_roles, cand_pad_mask=cand_pad, tok_match_targets=tok_targets,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert 0.0 <= metrics["group_acc"] <= 1.0


def test_margin_polish_bounded_zero_and_grad_flow() -> None:
    import copy
    from v3.model_v3 import InkTeXV3Config, InkTeXV3Model
    from v3.train_margin_polish_v3 import _compute_directional_margin_kl_loss, _disable_all_dropout

    cfg = InkTeXV3Config(
        vocab_size=32, d_model=64,
        decoder_layers=3, decoder_heads=4, decoder_ffn_dim=128,
    )
    # Build decoder-only stub without downloading timm backbone
    from v3.model_v3 import SharedBidiDecoderV3

    class _Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = SharedBidiDecoderV3(cfg)

    student = _Stub()
    _disable_all_dropout(student)
    ref_dec = copy.deepcopy(student.decoder).eval()
    for p in student.parameters():
        p.requires_grad_(False)
    for p in student.decoder.layers[-1].parameters():
        p.requires_grad_(True)
    for p in student.decoder.norm.parameters():
        p.requires_grad_(True)

    mem = torch.randn(1, 8, 64)
    mm = torch.zeros(1, 8, dtype=torch.bool)
    loss, m = _compute_directional_margin_kl_loss(
        student, ref_dec, mem, mm, [5, 6, 7], [[5, 8, 7], [5, 6, 9]],
        direction="l2r", bos_id=1, eos_id=3, pad_id=0,
        margin=0.5, rank_tau=0.5, lambda_rank=0.15, lambda_kl=0.50, replay_only=False,
    )
    assert m["kl"] < 1e-5, f"Initial KL vs identical reference should be ~0, got {m['kl']}"
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in student.decoder.layers[0].parameters())
    assert any(p.grad is not None for p in student.decoder.layers[-1].parameters())

