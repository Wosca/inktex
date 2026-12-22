from __future__ import annotations

import torch

from v4.critic_v4 import InkForgeCriticV4, InkForgeCriticV4Config
from v4.latex_prior_v4 import LatexPriorV4, LatexPriorV4Config, pack_l2r_r2l_batch
from v4.prepare_phase1_lm_data import LEAK_RE
from v4.train_critic_v4 import compute_auroc, compute_critic_loss


def test_latex_prior_v4_permutation_equivariance() -> None:
    torch.manual_seed(0)
    cfg = LatexPriorV4Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128, rerank_layers=1, rerank_heads=4, dropout=0.0)
    model = LatexPriorV4(cfg).eval()

    cands = [[5, 6, 7], [5, 8, 9, 10], [11, 12], [5, 6, 8]]
    perm = [2, 0, 3, 1]
    cands_p = [cands[i] for i in perm]

    l1, r1 = pack_l2r_r2l_batch(cands)
    l2, r2 = pack_l2r_r2l_batch(cands_p)
    with torch.no_grad():
        z1, m1, _ = model.score_candidate_groups(l1, r1, [4])
        z2, m2, _ = model.score_candidate_groups(l2, r2, [4])
    assert not m1.any() and not m2.any()
    expected = z1[0, perm]
    assert torch.allclose(z2[0], expected, atol=1e-5), f"Mismatch: {z2[0]} vs {expected}"


def test_leak_regex_filters_notes() -> None:
    assert LEAK_RE.search(r"x + 1 \text{wrong}") is not None
    assert LEAK_RE.search(r"\text{no solution}") is not None
    assert LEAK_RE.search(r"x^2 + y^2 = 1") is None


def test_critic_v4_forward_and_loss() -> None:
    cfg = InkForgeCriticV4Config(vocab_size=64, d_model=64, critic_layers=1, critic_heads=4, critic_ffn_dim=128)
    # Minimal fast vision config for unit test
    cfg.vision_cfg = {
        "preset": "inktex_v3_125m",
        "vision_backbone": "convnextv2_tiny.fcmae_ft_in22k_in1k_384",
        "vision_pretrained": False,
        "vision_in_chans": 2,
        "vision_fpn_dim": 64,
        "vision_height": 192,
        "vision_max_width": 256,
        "vision_global_layers": 1,
        "vision_global_heads": 4,
        "vision_global_ffn_dim": 128,
        "d_model": 64,
    }
    model = InkForgeCriticV4(cfg, vision_pretrained=False)
    imgs = torch.randint(0, 256, (2, 2, 192, 256), dtype=torch.uint8)  # uint8 strips, as strip_to_array gives
    widths = torch.tensor([180, 220])
    tok_ids = torch.tensor([[1, 5, 6, 7, 0], [1, 8, 9, 10, 11]])
    out = model(imgs, widths, tok_ids)
    assert out["verdict_logits"].shape == (2, 3)
    assert out["defect_cat_logits"].shape == (2, 9)
    assert out["quality_out"].shape == (2, 4)
    assert out["tok_defect_logits"].shape == (2, 4)

    batch = {
        "verdict_cls": torch.tensor([0, 2]),
        "cat_vec": torch.zeros(2, 9),
        "has_cat": torch.tensor([1.0, 1.0]),
        "quality_reg": torch.tensor([[0.8, 0.8], [0.4, 0.6]]),
        "quality_flags": torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
        "tok_labels": torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "tok_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    }
    loss, _ = compute_critic_loss(out, batch, torch.tensor([1.0, 1.0, 2.0]))
    assert torch.isfinite(loss)
    loss.backward()

    import numpy as np
    assert compute_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_star_dpo_critic_v4_gating() -> None:
    from inkforge.star_dpo import apply_critic_v4_gating

    verdicts = [
        (True, "x+1", "ok"),           # crisp winner -> stays ok
        (True, "x+1", "ok"),           # echo defect (high p_defect) -> demoted
        (True, "x+1", "ok"),           # echo defect (low p_clean) -> demoted
        (False, "y+1", "wrong_latex"), # crisp Adversarial Gold -> adv_gold
        (False, "y+1", "wrong_latex"), # real ugly wrong -> stays wrong_latex
        (False, "", "hit_cap"),        # untouched
    ]
    scores = {
        0: (0.90, 0.03),
        1: (0.60, 0.35),
        2: (0.40, 0.10),
        3: (0.85, 0.05),
        4: (0.20, 0.70),
    }
    fused = apply_critic_v4_gating(verdicts, scores)
    assert fused[0] == (True, "x+1", "ok")
    assert fused[1] == (False, "x+1", "critic_echo_defect")
    assert fused[2] == (False, "x+1", "critic_echo_defect")
    assert fused[3] == (False, "y+1", "adv_gold")
    assert fused[4] == (False, "y+1", "wrong_latex")
    assert fused[5] == (False, "", "hit_cap")


def test_width_bucket_batch_iterable() -> None:
    from v3.train_v3 import WidthBucketBatchIterable

    class _DummyDS:
        def set_epoch(self, ep: int) -> None:
            self.ep = ep

        def __iter__(self):
            widths = [180, 900, 200, 1400, 220, 950, 240, 1450]
            for i, w in enumerate(widths):
                yield {"id": i, "image": torch.zeros(2, 192, w), "image_width": w}

    ds = WidthBucketBatchIterable(_DummyDS(), batch_size=2, collate_fn=lambda xs: [x["image_width"] for x in xs])
    batches = list(ds)
    assert len(batches) == 4
    # Every emitted batch must lie in a single width bucket (no mixing 180px with 1450px!)
    from v3.vision_raster_v3 import select_width_bucket_v3

    for b in batches:
        assert len({select_width_bucket_v3(w) for w in b}) == 1
