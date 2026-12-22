"""Stage 2 InkTeX-Guided STaR + DPO Post-Training for InkForge.

Eliminates autoregressive exposure bias and boosts hard-structure accuracy (`\\sqrt`, `\\sum`, `\\lim`,
`\\Pr`, long trig/calculus expressions) by using Oscar's frozen InkTeX v2 recognizer as an automated
round-trip reward judge:

  1. Rollout phase (InkForge on GPU): generate K candidates per prompt across UniMER + curated hard prompts.
  2. Judge phase (InkTeX v2 on GPU, InkForge parked on CPU -> zero VRAM squeeze on 12 GB RTX 4070 Ti):
     score every geometry-gated rollout with InkTeX v2 bimodal recognition (`exact match` under Standardizer v2).
  3. STaR + DPO phase (InkForge + frozen ref_model on GPU):
     - DPO loss on `(winner, loser)` rollout pairs from the same prompt.
     - STaR SFT anchor loss on verified winners.
     - Real human replay loss from `inkforge_data_v2` so handwriting naturalness & writer styles never drift.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.composer import (  # noqa: E402
    DEFAULT_UNIMER_JSONL,
    passes_geometry_gate,
    smooth_strokes_catmull_rom,
    synthesize_realistic_times,
)
from inkforge.dataset import (  # noqa: E402
    DEFAULT_V2_CACHE_DIR,
    DEFAULT_V3_CACHE_DIR,
    InkForgeDataset,
    collate_inkforge_batch,
    normalize_and_resample_for_inkforge,
)
from inkforge.ink_prep import InkPrepPool, precomputed_sample, prepare_judge_row, timing_draws  # noqa: E402
from inkforge.model import InkForgeConfig, InkForgeModel  # noqa: E402
from inkforge.tokenizer import InkForgeTokenizer, tokenize_inkforge  # noqa: E402
from inkforge.train_inkforge import (  # noqa: E402
    PREVIEW_PROMPTS,
    render_preview_sheets,
    save_checkpoint,
    update_ema,
)
from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v2.eval_v2 import (  # noqa: E402
    _featurize_eval_batch,
    _prepare_row_vision,
    _safe_std_v2,
    load_v2_checkpoint,
)
from v2.vision_raster import WIDTH_BUCKETS_V2, select_width_bucket  # noqa: E402

DEFAULT_INKTEX_V2_CKPT = Path(r"E:\math-recogniser-training\inktex_v2\release_v2\inktex_v2_release.pt")
V2_FALLBACK_STYLE_BANK = Path(r"E:\math-recogniser-training\inkforge_v2_model\writer_styles.npz")


def build_hard_prompt_pool(
    tokenizer: InkForgeTokenizer,
    *,
    unimer_path: Path = DEFAULT_UNIMER_JSONL,
    max_unimer: int = 25000,
    prompt_mode: str = "mixed",
    seed: int = 42,
) -> list[str]:
    """Build a diverse LaTeX prompt pool heavy on radicals, sums, limits, fractions, trig, and rare STEM symbols.

    `prompt_mode`:
      - `"mixed"` (default): curated hard structures + 25k UniMER formulas.
      - `"weak_symbols"` (Stage 2.5): laser-focused on InkForge's measured weak spots (`\\ln`, `\\log`,
        `\\bar`/`\\hat`/`\\tilde`, `\\binom`, rare Greek `\\xi,\\zeta,\\eta,\\kappa,\\Psi,\\Phi,\\Omega`,
        `\\prod`, `\\lim`, `\\sum`, `\\text{if } x > k`, logic/sets, and physics equations).
    """
    rng = random.Random(seed)
    prompts: list[str] = []

    vars_a = ["x", "y", "z", "t", "n", "k", "a", "b", "c", "r", "u", "v"]
    caps = ["A", "B", "C", "E", "F", "P", "X", "Y"]
    digits = ["2", "3", "4", "5", "6", "7", "8", "9"]
    greeks = [r"\alpha", r"\beta", r"\gamma", r"\theta", r"\lambda", r"\mu", r"\sigma", r"\omega"]
    rare_greeks = [r"\xi", r"\zeta", r"\eta", r"\kappa", r"\tau", r"\rho", r"\chi", r"\varphi", r"\psi", r"\phi"]
    cap_greeks = [r"\Psi", r"\Phi", r"\Omega", r"\Lambda", r"\Gamma", r"\Delta", r"\Sigma"]
    idx_vars = ["i", "j", "k", "m"]

    if prompt_mode == "eos_roots_polish":
        short_vars = ["x", "y", "z", "q", "u", "s", "p", "r", "t", "n", r"\phi", r"\lambda"]
        short_caps = ["A", "B", "F", "G", "I", "M", "P", "Q", "R", "S", "MR", "AB"]
        fns = [r"\ln", r"\log", r"\exp", r"\sin", r"\cos", r"\tan"]
        rel_ops = ["<", ">", r"\leq", r"\geq", "="]
        for _ in range(7200):
            v1, v2, v3 = rng.sample(vars_a, 3)
            c1, c2 = rng.sample(caps, 2)
            d1, d2 = rng.choice(digits), rng.choice(digits)
            op = rng.choice(["+", "-"])
            g1, g2 = rng.sample(rare_greeks, 2)
            cg1 = rng.choice(cap_greeks)
            iv = rng.choice(idx_vars)
            bucket = rng.random()
            if bucket < 0.32:
                # Short trailing-`=` prefixes, matrix/cases cells, and tricky single-char cells (cures Dry60 hit_cap!)
                sb = rng.randrange(7)
                if sb == 0:
                    p = f"{rng.choice(short_caps)} ="
                elif sb == 1:
                    p = f"{rng.choice(['f', 'g', 'h', 'p'])}({v1}) ="
                elif sb == 2:
                    p = f"\\text{{if }} {v1} {rng.choice(rel_ops)} {rng.choice(['-', ''])}{d1}"
                elif sb == 3:
                    lo = rng.randint(-9, 2)
                    hi = lo + rng.randint(1, 6)
                    p = f"\\text{{if }} {lo} < {v1} \\leq {hi}"
                elif sb == 4:
                    p = r"\text{otherwise}"
                elif sb == 5:
                    p = rng.choice(short_vars)
                else:
                    p = f"{v1}_{d1} =" if rng.random() < 0.5 else f"({v1} {op} {d1})^{d2}"
            elif bucket < 0.68:
                # Native \sqrt and \bar/\overline prompts (cures stalled radical roofs!)
                rb = rng.randrange(11)
                if rb == 0:
                    p = f"\\sqrt{{{v1}^2 {op} {v2}^2}}"
                elif rb == 1:
                    p = f"\\sqrt{{{v1}^2 {op} {d1}{v2}{v3}}}"
                elif rb == 2:
                    p = f"\\sqrt{{{v1}^2 + {v2}^2 + {v3}^2}}"
                elif rb == 3:
                    p = f"\\sqrt{{1 - \\cos^2 {rng.choice(greeks)}}}"
                elif rb == 4:
                    p = f"\\sqrt{{\\frac{{{v1}+1}}{{{v1}-1}}}}"
                elif rb == 5:
                    p = f"\\sqrt{{{d1}\\pi {v1}}}"
                elif rb == 6:
                    p = f"{v1} = \\sqrt{{{d1}{v2} {op} {d2}}}"
                elif rb == 7:
                    p = f"\\sqrt{{{v1}}} + \\sqrt{{{v2}}} = {d1}"
                elif rb == 8:
                    p = f"\\bar{{{v1}}} + \\bar{{{v2}}} = \\bar{{{v3}}}"
                elif rb == 9:
                    p = f"P({c1}|\\bar{{{c2}}}) P(\\bar{{{c2}}})"
                else:
                    p = f"\\overline{{{c1}{c2}}} = \\overline{{{v1}{v2}}}"
            else:
                # Hard native v3 STEM symbols (preserves 2x Hard12 lead!)
                hb = rng.randrange(9)
                if hb == 0:
                    p = f"{rng.choice(fns)}({v1} {op} {d1}) = {v2}"
                elif hb == 1:
                    p = f"\\ln({v1}) + \\ln({v2}) = \\ln({v1}{v2})"
                elif hb == 2:
                    p = f"{g1} + {g2} = {rng.choice(rare_greeks)} {v1} {op} {cg1}({v2})"
                elif hb == 3:
                    p = f"\\hat{{{v1}}} \\cdot \\bar{{{v2}}} + \\tilde{{{g1}}} \\equiv 0"
                elif hb == 4:
                    p = f"\\sum_{{{iv}=0}}^\\infty \\frac{{{v1}^{iv}}}{{{iv}!}}"
                elif hb == 5:
                    p = f"\\prod_{{{iv}=1}}^{v1} (1 + {v2}_{iv})"
                elif hb == 6:
                    p = f"\\lim_{{{v1} \\rightarrow 0}} \\frac{{e^{v1}-1}}{{{v1}}}"
                elif hb == 7:
                    p = f"\\nabla \\times \\vec{{{c1}}} = -\\frac{{\\partial \\vec{{{c2}}}}}{{\\partial {v1}}}"
                else:
                    p = f"\\forall {v1} \\in \\mathbb{{R}}, \\exists {v2} \\in \\mathbb{{Z}}"
            if not tokenizer.has_unk(p) and len(tokenize_inkforge(p)) <= 42:
                prompts.append(p)
        if unimer_path.is_file():
            from inkforge.composer import _clean_unimer_latex
            unimer_mix: list[str] = []
            with unimer_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if len(unimer_mix) >= 8000:
                        break
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    tex = _clean_unimer_latex((rec.get("normalized_latex") or rec.get("latex") or rec.get("text") or "").strip())
                    if not tex or len(tex) > 80 or r"\begin{" in tex or r"\\" in tex or tokenizer.has_unk(tex):
                        continue
                    toks = tokenize_inkforge(tex)
                    if 3 <= len(toks) <= 36:
                        unimer_mix.append(tex)
            rng.shuffle(unimer_mix)
            prompts.extend(unimer_mix[:2400])
        seen_e: set[str] = set()
        uniq_e = [p for p in prompts if not (p in seen_e or seen_e.add(p))]
        rng.shuffle(uniq_e)
        return uniq_e

    if prompt_mode == "weak_symbols":
        for _ in range(8000):
            v1, v2, v3 = rng.sample(vars_a, 3)
            c1, c2 = rng.sample(caps, 2)
            d1, d2 = rng.choice(digits), rng.choice(digits)
            op = rng.choice(["+", "-"])
            g1, g2 = rng.sample(rare_greeks, 2)
            cg1, cg2 = rng.sample(cap_greeks, 2)
            iv = rng.choice(idx_vars)
            b = rng.randrange(18)
            if b == 0:
                p = f"\\ln({v1} {op} {d1}) = {v2}"
            elif b == 1:
                p = f"\\ln({d1}{v1}^2 {op} {d2}) + \\log({v2})"
            elif b == 2:
                p = f"\\frac{{d}}{{d{v1}}} \\ln({v1} + {d1}) = \\frac{{1}}{{{v1} + {d1}}}"
            elif b == 3:
                p = f"P({c1} | \\bar{{{c2}}}) P(\\bar{{{c2}}}) = P({c1} \\cap \\bar{{{c2}}})"
            elif b == 4:
                p = f"\\bar{{{v1}}} + \\hat{{{v2}}} = \\tilde{{{g1}}}"
            elif b == 5:
                p = f"\\sum_{{{iv}=0}}^\\infty \\frac{{{v1}^{iv}}}{{{iv}!}} = e^{v1}"
            elif b == 6:
                g3 = rng.choice([g for g in rare_greeks if g not in (g1, g2)])
                p = f"{g1} + {g2} = {g3} {v1} {op} {cg1}({v2})"
            elif b == 7:
                p = f"\\Psi({v1},{v2}) = \\Phi({v1}) e^{{-i \\omega {v2}}}"
            elif b == 8:
                p = f"\\prod_{{{iv}=1}}^{v1} (1 + \\frac{{1}}{{{iv}}}) = {v1} + 1"
            elif b == 9:
                p = f"\\lim_{{{v1} \\rightarrow \\infty}} (1 + \\frac{{1}}{{{v1}}})^{v1} = e"
            elif b == 10:
                p = f"\\sum_{{{iv}=1}}^{v1} {iv} = \\frac{{{v1}({v1}+1)}}{{2}}"
            elif b == 11:
                p = f"\\text{{if }} {v1} > {d1}"
            elif b == 12:
                p = f"\\forall {v1} \\in \\mathbb{{R}}, \\exists {v2} \\in \\mathbb{{Z}}"
            elif b == 13:
                p = f"\\sqrt{{{v1}^2 {op} {d1}{v2}{v3}}}"
            elif b == 14:
                p = f"\\sqrt{{{v1}^2 + {v2}^2}} = {v3}"
            elif b == 15:
                p = f"\\sqrt{{{d1} + \\sqrt{{{v1}^2 {op} {v2}^2}}}}"
            elif b == 16:
                p = f"\\bar{{{c1}}} + \\overline{{{c1}{c2}}} = {d1}"
            else:
                p = f"\\nabla \\times \\vec{{{c1}}} = -\\frac{{\\partial \\vec{{{c2}}}}}{{\\partial {v1}}}"
            if not tokenizer.has_unk(p) and len(tokenize_inkforge(p)) <= 42:
                prompts.append(p)
        # Also mix 2,000 hard UniMER formulas containing rare symbols (\ln, \bar, \hat, \tilde, \binom, rare Greek)
        if unimer_path.is_file():
            rare_markers = (r"\ln", r"\log", r"\bar", r"\hat", r"\tilde", r"\binom", r"\xi", r"\zeta", r"\eta", r"\kappa", r"\Psi", r"\Phi", r"\Omega", r"\prod", r"\nabla", r"\forall", r"\exists")
            unimer_rare: list[str] = []
            with unimer_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if len(unimer_rare) >= 6000:
                        break
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    tex = (rec.get("latex") or rec.get("text") or "").strip()
                    if not tex or len(tex) > 80 or r"\begin{" in tex or r"\\" in tex:
                        continue
                    if not any(m in tex for m in rare_markers):
                        continue
                    if tokenizer.has_unk(tex):
                        continue
                    toks = tokenize_inkforge(tex)
                    if 4 <= len(toks) <= 36:
                        unimer_rare.append(tex)
            rng.shuffle(unimer_rare)
            prompts.extend(unimer_rare[:2000])
        seen: set[str] = set()
        uniq = [p for p in prompts if not (p in seen or seen.add(p))]
        rng.shuffle(uniq)
        return uniq

    # 1. Curated programmatic hard-structure prompts (heavy on v1/v2 failure modes, especially \sum!)
    for _ in range(5000):
        v1, v2, v3 = rng.sample(vars_a, 3)
        d1, d2 = rng.choice(digits), rng.choice(digits)
        op = rng.choice(["+", "-"])
        g1, g2 = rng.sample(greeks, 2)
        iv = rng.choice(idx_vars)
        c = rng.randrange(13)
        if c == 0:
            p = f"\\sqrt{{{v1}^2 {op} {d1}{v2}{v3}}}"
        elif c == 1:
            p = f"\\sqrt{{{v1}^2 {op} {v2}^2}}"
        elif c == 2:
            p = f"\\sum_{{{iv}=1}}^{v1} {iv} = \\frac{{{v1}({v1}+1)}}{{{d2}}}"
        elif c == 3:
            p = f"\\sum_{{{iv}=1}}^{v1} {v2}_{iv} = {v3}"
        elif c == 4:
            p = f"\\sum_{{{iv}=0}}^\\infty {v1}^{iv} = \\frac{{1}}{{1-{v1}}}"
        elif c == 5:
            p = f"\\sum_{{{iv}=1}}^{v1} {iv}^2 = \\frac{{{v1}({v1}+1)(2{v1}+1)}}{{6}}"
        elif c == 6:
            p = f"\\lim_{{{v1} \\rightarrow 0}} \\frac{{\\sin {v1}}}{{{v1}}} = 1"
        elif c == 7:
            p = f"\\sin^2 {g1} + \\cos^2 {g1} = 1"
        elif c == 8:
            p = f"\\Pr(A \\cap B) = \\Pr(A)\\Pr(B)"
        elif c == 9:
            p = f"\\forall {v1} \\in \\mathbb{{R}}, {v1}^2 \\geq 0"
        elif c == 10:
            p = f"\\int_0^\\infty e^{{-{v1}}} d{v1} = 1"
        elif c == 11:
            p = f"\\frac{{\\partial f}}{{\\partial {v1}}} + \\frac{{\\partial f}}{{\\partial {v2}}}"
        else:
            p = f"\\Delta {v1} = {g1} {g2}"
        if not tokenizer.has_unk(p) and len(tokenize_inkforge(p)) <= 48:
            prompts.append(p)

    # 2. Real-world STEM single-line formulas from UniMER
    if unimer_path.is_file():
        unimer_cands: list[str] = []
        with unimer_path.open("r", encoding="utf-8") as f:
            for line in f:
                if len(unimer_cands) >= max_unimer * 3:
                    break
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                tex = (rec.get("latex") or rec.get("text") or "").strip()
                if not tex or len(tex) > 95 or r"\begin{" in tex or r"\\" in tex:
                    continue
                if tokenizer.has_unk(tex):
                    continue
                toks = tokenize_inkforge(tex)
                if 3 <= len(toks) <= 44:
                    unimer_cands.append(tex)
        rng.shuffle(unimer_cands)
        prompts.extend(unimer_cands[:max_unimer])

    # Deduplicate while preserving variety
    seen: set[str] = set()
    uniq: list[str] = []
    for p in prompts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    rng.shuffle(uniq)
    return uniq


def load_prompt_bank_jsonl(
    path: Path,
    tokenizer: InkForgeTokenizer,
    *,
    max_tokens: int = 44,
    seed: int = 42,
) -> list[str]:
    """Load single-line zero-UNK prompts from a curated JSONL prompt bank (e.g. targeted_stem_prompts_75k.jsonl)."""
    rng = random.Random(seed)
    prompts: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            tex = str(rec.get("latex") or rec.get("normalized_latex") or rec.get("text") or "").strip()
            if not tex or tex in seen or len(tex) > 120 or r"\begin{" in tex or r"\\" in tex:
                continue
            if tokenizer.has_unk(tex):
                continue
            toks = tokenize_inkforge(tex)
            if 2 <= len(toks) <= max_tokens:
                seen.add(tex)
                prompts.append(tex)
    rng.shuffle(prompts)
    return prompts


def _load_judge_checkpoint(path: Path) -> tuple[torch.nn.Module, Any, bool]:
    """Load either an InkTeX v3 (`inktex-v3-checkpoint-v1`) or InkTeX v2 judge on CPU."""
    peek = torch.load(path, map_location="cpu", weights_only=False)
    is_v3 = peek.get("format") == "inktex-v3-checkpoint-v1"
    del peek
    if is_v3:
        from v3.model_v3 import load_v3_checkpoint

        model, tok, _ = load_v3_checkpoint(path, torch.device("cpu"), use_ema=True)
        return model, tok, True
    model, tok, _ = load_v2_checkpoint(path, None, torch.device("cpu"), use_ema=True)
    return model, tok, False


def apply_critic_v4_gating(
    verdicts: Sequence[tuple[bool, str, str]],
    critic_scores: dict[int, tuple[float, float]],
    *,
    defect_thresh: float = 0.30,  # gates are on raw p_defect; the 2x defect class weight makes 0.30 a true ~0.18, 0.12 a true ~0.06
    clean_min: float = 0.45,
    adv_gold_clean_min: float = 0.72,
    adv_gold_defect_max: float = 0.12,
) -> list[tuple[bool, str, str]]:
    """Fuse InkTeX verdicts with InkForgeCriticV4 `(p_clean, p_true_defect)` to break the echo chamber.

    - InkTeX `ok` + Critic defect (`p_defect >= defect_thresh` or `p_clean < clean_min`) -> `(False, pred, "critic_echo_defect")`.
    - InkTeX `wrong_latex` + Critic crisp (`p_clean >= adv_gold_clean_min` and `p_defect <= adv_gold_defect_max`) -> `(False, pred, "adv_gold")`
      so crisp handwriting that merely tripped the recognizer is harvested as Adversarial Gold instead of penalized!
    - Either verdict without a finite critic score -> `(False, pred, "critic_unscored")`: neither winner, loser nor gold.
    """
    fused: list[tuple[bool, str, str]] = []
    for i, (ok, pred, reason) in enumerate(verdicts):
        sc = critic_scores.get(i)
        if sc is None or not all(math.isfinite(p) for p in sc):
            unscored = reason in ("ok", "wrong_latex")
            fused.append((False, pred, "critic_unscored") if unscored else (ok, pred, reason))
            continue
        p_clean, p_defect = sc
        if ok and reason == "ok":
            if p_defect >= defect_thresh or p_clean < clean_min:
                fused.append((False, pred, "critic_echo_defect"))
            else:
                fused.append((True, pred, "ok"))
        elif (not ok) and reason == "wrong_latex":
            if p_clean >= adv_gold_clean_min and p_defect <= adv_gold_defect_max:
                fused.append((False, pred, "adv_gold"))
            else:
                fused.append((False, pred, "wrong_latex"))
        else:
            fused.append((ok, pred, reason))
    return fused


def raw_trace_to_inkforge_item(
    raw_trace: dict[str, np.ndarray] | None,
    token_ids: Sequence[int],
    style_z: np.ndarray,
) -> dict[str, Any] | None:
    """Wrap exact raw rollout actions & pen targets with ZERO resampling or fabricated EOS."""
    if not raw_trace:
        return None
    s_in = np.asarray(raw_trace["stroke_inputs"], dtype=np.float32)
    t_dx = np.asarray(raw_trace["target_dx"], dtype=np.float32)
    t_dy = np.asarray(raw_trace["target_dy"], dtype=np.float32)
    t_pen = np.asarray(raw_trace["target_pen"], dtype=np.int64)
    if len(t_pen) < 2:
        return None
    return {
        "token_ids": np.asarray(token_ids, dtype=np.int64),
        "stroke_inputs": s_in,
        "target_dx": t_dx,
        "target_dy": t_dy,
        "target_pen": t_pen,
        "style_z": np.asarray(style_z, dtype=np.float32),
    }


_ZERO_COUNT_FUNC_RE = re.compile(
    r"\\(ln|exp|det|max|min|cot|sec|csc|sinh|cosh|tanh|arcsin|arccos|arctan|arg|deg|dim|gcd|ker)(?![a-zA-Z])"
)
_SINGLE_TOKEN_BRACE_RE = re.compile(r"([_^])\{\s*(\\[a-zA-Z]+|[A-Za-z0-9])\s*\}")


def normalize_cell_for_inkforge(latex: str) -> str:
    """Map zero-training-count tokens & redundant single-token braces to InkForge v2's trained format.

    Only used when conditioning InkForge's text encoder — the original canonical LaTeX is ALWAYS preserved
    for the InkTeX v2 judge and the saved dataset label!
    """
    s = latex.strip()
    s = re.sub(r"\\bar(?![a-zA-Z])", r"\\overline", s)
    s = re.sub(r"\\widehat(?![a-zA-Z])", r"\\hat", s)
    s = re.sub(r"\\widetilde(?![a-zA-Z])", r"\\tilde", s)
    s = _ZERO_COUNT_FUNC_RE.sub(r"\\text{\1}", s)
    s = re.sub(r"\\(?:mathbf|boxed)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ")
    s = _SINGLE_TOKEN_BRACE_RE.sub(r"\1\2", s)
    return s


def _canonicalize_judge_latex(latex: str) -> str:
    """Fold harmless notation aliases before InkTeX v2 token comparison."""
    s = latex.strip()
    s = re.sub(r"\\(?:mathrm|operatorname|text)\s*\{\s*Pr\s*\}", r"\\Pr", s)
    s = s.replace(r"\dots", r"\ldots")
    # Visually identical handwritten accent/overbar aliases for frozen InkTeX v2 judge vocab
    s = re.sub(r"\\overline(?![a-zA-Z])", r"\\bar", s)
    s = re.sub(r"\\widetilde(?![a-zA-Z])", r"\\tilde", s)
    s = re.sub(r"\\widehat(?![a-zA-Z])", r"\\hat", s)
    # Fold bare function names emitted without backslash by InkTeX v2 (e.g. `sin x` -> `\sin x`, `sinx` -> `\sin x`)
    s = re.sub(r"(?<!\\)\b(sin|cos|tan|cot|sec|csc|ln|log|exp|lim|det|max|min)\b", r"\\\1", s)
    s = re.sub(r"(?<!\\)(?<![a-zA-Z])(sin|cos|tan|cot|sec|csc|ln|log|exp)([xyztu])\b", r"\\\1 \2", s)
    return s


def _encode_rollout_prompt(latex: str, tokenizer: InkForgeTokenizer, max_len: int, *, v3: bool) -> list[int]:
    if not v3:
        return tokenizer.encode(normalize_cell_for_inkforge(latex), max_len=max_len)
    # Prevent the legacy tokenizer from collapsing explicitly braced scripts.
    marker = "\ue000"
    marked = re.sub(r"([_^])(\s*\{)", rf"\1{marker}\2", latex)
    marked = re.sub(r"(\\text\s*\{[^{}]*\s)(\})", rf"\1{marker}\2", marked)
    tokens = [token for token in tokenize_inkforge(marked) if token != marker]
    ids = [tokenizer.token_to_id.get(token, tokenizer.unk_id) for token in tokens[: max_len - 2]]
    return [tokenizer.bos_id, *ids, tokenizer.eos_id]


def strokes_to_inkforge_item(
    strokes: Sequence[np.ndarray],
    token_ids: Sequence[int],
    style_z: np.ndarray,
    cfg: InkForgeConfig,
) -> dict[str, Any] | None:
    """Convert generated strokes into an autoregressive InkForge training item (inputs + targets)."""
    norm = normalize_and_resample_for_inkforge(
        strokes, spacing=cfg.resample_spacing, max_points=cfg.max_stroke_points, coord_clip=cfg.coord_clip
    )
    if norm is None:
        return None
    xy, pen = norm
    n_steps = len(xy)
    if n_steps < 2:
        return None
    deltas = np.diff(xy, axis=0)
    target_dx = np.zeros((n_steps,), dtype=np.float32)
    target_dy = np.zeros((n_steps,), dtype=np.float32)
    target_pen = np.full((n_steps,), 2, dtype=np.int64)
    target_dx[:-1] = np.clip(deltas[:, 0], -cfg.coord_clip, cfg.coord_clip)
    target_dy[:-1] = np.clip(deltas[:, 1], -cfg.coord_clip, cfg.coord_clip)
    target_pen[:-1] = pen[1:]

    stroke_in = np.zeros((n_steps, 7), dtype=np.float32)
    stroke_in[0, 6] = 1.0
    if n_steps > 1:
        stroke_in[1:, 0] = target_dx[:-1]
        stroke_in[1:, 1] = target_dy[:-1]
        stroke_in[1:, 2] = np.clip(xy[1:, 0], -cfg.abs_x_clip, cfg.abs_x_clip)
        stroke_in[1:, 3] = np.clip(xy[1:, 1], -cfg.abs_y_clip, cfg.abs_y_clip)
        stroke_in[1:, 4] = (target_pen[:-1] == 0).astype(np.float32)
        stroke_in[1:, 5] = (target_pen[:-1] == 1).astype(np.float32)

    return {
        "token_ids": np.asarray(token_ids, dtype=np.int64),
        "stroke_inputs": stroke_in,
        "target_dx": target_dx,
        "target_dy": target_dy,
        "target_pen": target_pen,
        "style_z": np.asarray(style_z, dtype=np.float32),
    }


def collate_rollout_items(items: Sequence[dict[str, Any]], pad_id: int = 0) -> dict[str, Tensor]:
    b = len(items)
    max_l = max(len(it["token_ids"]) for it in items)
    max_t = max(len(it["target_pen"]) for it in items)
    token_ids = torch.full((b, max_l), pad_id, dtype=torch.long)
    stroke_inputs = torch.zeros((b, max_t, 7), dtype=torch.float32)
    target_dx = torch.zeros((b, max_t), dtype=torch.float32)
    target_dy = torch.zeros((b, max_t), dtype=torch.float32)
    target_pen = torch.full((b, max_t), 2, dtype=torch.long)
    stroke_mask = torch.zeros((b, max_t), dtype=torch.bool)
    style_z = torch.from_numpy(np.stack([it["style_z"] for it in items], axis=0))
    for i, it in enumerate(items):
        l = len(it["token_ids"])
        t = len(it["target_pen"])
        token_ids[i, :l] = torch.from_numpy(it["token_ids"])
        stroke_inputs[i, :t] = torch.from_numpy(it["stroke_inputs"])
        target_dx[i, :t] = torch.from_numpy(it["target_dx"])
        target_dy[i, :t] = torch.from_numpy(it["target_dy"])
        target_pen[i, :t] = torch.from_numpy(it["target_pen"])
        stroke_mask[i, :t] = True
    return {
        "token_ids": token_ids,
        "stroke_inputs": stroke_inputs,
        "target_dx": target_dx,
        "target_dy": target_dy,
        "target_pen": target_pen,
        "stroke_mask": stroke_mask,
        "style_z": style_z,
    }


@torch.inference_mode()
def judge_rollouts_with_inktex(
    judge_model: torch.nn.Module,
    judge_tok: Any,
    rollout_rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    min_token_prob: float = 0.0,
    judge_v3: bool = False,
    prep_pool: InkPrepPool | None = None,
) -> list[tuple[bool, str, str]]:
    """Run InkTeX v2 or v3 bimodal greedy recognition on rollouts and return `(exact_ok, pred_latex, reason)`.

    Low-confidence exact matches return `"low_conf"`. Confidence includes EOS and
    excludes padding after EOS. A threshold of zero uses the original decode path.
    `prep_pool` moves smoothing, raster and chunking to worker processes with identical results.
    """
    if not 0.0 <= min_token_prob <= 1.0:
        raise ValueError("min_token_prob must be in [0, 1]")
    judge_model.eval()
    n = len(rollout_rows)
    out: list[tuple[bool, str, str]] = [(False, "", "unknown")] * n
    if n == 0:
        return out

    if judge_v3:
        from v3.eval_v3 import featurize_eval_rows as _featurize_v3
        from v3.tokenizer_v3 import safe_standardize_v3 as _std_v3
        from v3.vision_raster_v3 import render_strokes_to_strip_v3, select_width_bucket_v3, strip_to_array

    rng = np.random.default_rng(12345)
    bucket_groups: dict[int, list[int]] = {}
    prepared_rows: list[dict[str, Any] | None] = [None] * n
    pool_rows: list[int] = []
    pool_tasks: list[tuple[Sequence[np.ndarray], int, bool]] = []
    times_offset = 0
    use_pool = prep_pool is not None and prep_pool.use_for(n)
    for i, r in enumerate(rollout_rows):
        strokes = r["strokes"]
        if not r["finished"]:
            out[i] = (False, "", "hit_cap")
            continue
        if not passes_geometry_gate(r["latex"], strokes):
            out[i] = (False, "", "geom_fail")
            continue
        if use_pool:
            pool_rows.append(i)
            pool_tasks.append((strokes, times_offset, judge_v3))
            times_offset += timing_draws(strokes)
            continue
        smoothed = smooth_strokes_catmull_rom(strokes, subdivisions=2)
        times = synthesize_realistic_times(smoothed, rng)
        row_obj = {"id": f"r{i}", "strokes": smoothed, "times": times, "target": r["latex"]}
        try:
            if judge_v3:
                strip = render_strokes_to_strip_v3(smoothed)
                img_t = torch.from_numpy(strip_to_array(strip))
                w = int(strip.image_width)
                bk = select_width_bucket_v3(w)
            else:
                img_t, w = _prepare_row_vision(row_obj)
                bk = select_width_bucket(w, WIDTH_BUCKETS_V2)
            row_obj["_cached_image"] = img_t
            row_obj["_cached_width"] = w
            prepared_rows[i] = row_obj
            bucket_groups.setdefault(bk, []).append(i)
        except Exception:
            out[i] = (False, "", "raster_fail")
            continue

    if use_pool:
        for i, prepared in zip(pool_rows, prep_pool.map(prepare_judge_row, pool_tasks)):
            if prepared is None:
                out[i] = (False, "", "raster_fail")
                continue
            w = prepared["image_width"]
            bk = select_width_bucket_v3(w) if judge_v3 else select_width_bucket(w, WIDTH_BUCKETS_V2)
            prepared_rows[i] = {"precomputed": precomputed_sample(f"r{i}", rollout_rows[i]["latex"], prepared)}
            bucket_groups.setdefault(bk, []).append(i)

    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    max_dec_tokens = 96
    for bk in sorted(bucket_groups.keys()):
        idxs = bucket_groups[bk]
        for start in range(0, len(idxs), batch_size):
            sub_idxs = idxs[start : start + batch_size]
            sub_rows = [prepared_rows[i] for i in sub_idxs]
            if judge_v3:
                batch = _featurize_v3(sub_rows, use_vision=True, use_strokes=True, pad_id=judge_tok.pad_id)
            else:
                batch = _featurize_eval_batch(sub_rows, use_vision=True, use_strokes=True, pad_id=judge_tok.pad_id)
            cp = batch["chunk_points"].to(device, non_blocking=True)
            cpm = batch["chunk_point_mask"].to(device, non_blocking=True)
            cm = batch["chunk_meta"].to(device, non_blocking=True)
            ck = batch["chunk_mask"].to(device, non_blocking=True)
            imgs = batch["images"].to(device, non_blocking=True)
            img_w = batch["image_widths"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                mem, mem_mask, _ = judge_model.encode(
                    images=imgs,
                    image_widths=img_w,
                    chunk_points=cp,
                    chunk_point_mask=cpm,
                    chunk_meta=cm,
                    chunk_mask=ck,
                    modality_mode="auto",
                )
                decoder = judge_model.decoder
                step_logits: list[Tensor] = []
                hook = None
                if min_token_prob:
                    # The cached decoder already computes these logits for its argmax.
                    def capture_logits(_module: torch.nn.Module, _inputs: tuple[Tensor, ...], logits: Tensor) -> None:
                        step_logits.append(logits[:, 0])

                    hook = decoder.output.register_forward_hook(capture_logits)
                try:
                    pred_ids = decoder.decode_greedy_cached(
                        mem,
                        mem_mask,
                        bos_id=judge_tok.bos_l2r_id,
                        eos_id=judge_tok.eos_id,
                        pad_id=judge_tok.pad_id,
                        max_tokens=max_dec_tokens,
                    )
                finally:
                    if hook is not None:
                        hook.remove()
                if min_token_prob and pred_ids.shape[1]:
                    if len(step_logits) != pred_ids.shape[1]:
                        raise RuntimeError("InkTeX decoder did not emit one logit vector per decoded token")
                    logits = torch.stack(step_logits, dim=1)
                    probs = logits.softmax(-1, dtype=torch.float32).gather(-1, pred_ids.unsqueeze(-1)).squeeze(-1)
                    eos = pred_ids.eq(judge_tok.eos_id).long()
                    after_eos = eos.cumsum(dim=1) - eos > 0
                    confidence = ((probs >= min_token_prob) | after_eos).all(dim=1, keepdim=True)
                    decoded = torch.cat((confidence, pred_ids), dim=1).cpu().tolist()
                    confident = [bool(row[0]) for row in decoded]
                    pred_ids_list = [row[1:] for row in decoded]
                else:
                    confident = [True] * len(sub_idxs)
                    pred_ids_list = pred_ids.cpu().tolist()
            for idx, pred_ids, high_confidence in zip(sub_idxs, pred_ids_list, confident):
                pred_tex = judge_tok.decode(pred_ids)
                if len(pred_ids) >= max_dec_tokens - 1 and judge_tok.eos_id not in pred_ids:
                    out[idx] = (False, pred_tex, "decode_cap")
                    continue
                std_fn = _std_v3 if judge_v3 else _safe_std_v2
                t_toks = tokenize_latex(std_fn(_canonicalize_judge_latex(rollout_rows[idx]["latex"])))
                p_toks = tokenize_latex(std_fn(_canonicalize_judge_latex(pred_tex)))
                if bool(t_toks) and p_toks == t_toks:
                    out[idx] = (high_confidence, pred_tex, "ok" if high_confidence else "low_conf")
                else:
                    out[idx] = (False, pred_tex, "wrong_latex")
    return out


@torch.inference_mode()
def _generate_rollouts_chunked(
    ema_model: InkForgeModel,
    tokenizer: InkForgeTokenizer,
    exp_enc: Sequence[Sequence[int]],
    z_np: np.ndarray,
    device: torch.device,
    *,
    temperature: float,
    cfg_scale: float,
    max_seqs_per_chunk: int = 256,
) -> tuple[list[list[np.ndarray]], list[dict[str, Any]]]:
    """Generate rollouts in length-sorted chunks sized by the KV-cache budget, halving on CUDA OOM.

    Results come back in the caller's order. A chunk runs until its slowest row ends, so rows are
    grouped by prompt length. The budget (sequences x steps) is the one `generate_overnight` uses.
    """
    n = len(exp_enc)
    order = sorted(range(n), key=lambda i: len(exp_enc[i]))
    full_cap = int(ema_model.cfg.max_stroke_points)
    kv_budget = 45056 if abs(float(cfg_scale) - 1.0) > 1e-4 else 90112
    all_strokes: list[list[np.ndarray]] = [[] for _ in range(n)]
    all_meta: list[dict[str, Any]] = [{} for _ in range(n)]
    chunk_sz = max(4, min(max_seqs_per_chunk, n))
    pos = 0

    def step_cap(rank: int) -> int:
        return min(full_cap, 30 * len(exp_enc[order[rank]]) + 96)

    while pos < n:
        size = min(chunk_sz, n - pos)
        while size > 4 and size * step_cap(pos + size - 1) > kv_budget:
            size -= 1
        end = pos + size
        ids = order[pos:end]
        sub_enc = [exp_enc[i] for i in ids]
        max_l = max(len(e) for e in sub_enc)
        tok_t = torch.full((len(sub_enc), max_l), tokenizer.pad_id, dtype=torch.long, device=device)
        for i, e in enumerate(sub_enc):
            tok_t[i, : len(e)] = torch.tensor(e, dtype=torch.long, device=device)
        z_t = torch.from_numpy(z_np[ids]).to(device)
        try:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                st_chunk, meta_chunk = ema_model.generate_batch(
                    tok_t,
                    style_z=z_t,
                    temperature=temperature,
                    pen_temperature=1.0,
                    cfg_scale=cfg_scale,
                    max_steps=step_cap(end - 1),
                    return_meta=True,
                    return_actions=True,
                )
            for i, st, meta in zip(ids, st_chunk, meta_chunk):
                all_strokes[i], all_meta[i] = st, meta
            pos = end
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if size <= 4:
                raise
            chunk_sz = max(4, size // 2)
            print(f"[star-dpo] CUDA OOM during rollout; backing off chunk size to {chunk_sz}", flush=True)
    return all_strokes, all_meta


@torch.inference_mode()
def _evaluate_fixed_prompts(
    ema_model: InkForgeModel,
    judge_model: torch.nn.Module,
    judge_tok: Any,
    tokenizer: InkForgeTokenizer,
    eval_prompts: Sequence[str],
    eval_zs: np.ndarray,
    device: torch.device,
    *,
    temperature: float,
    cfg_scale: float,
    judge_batch_size: int,
    min_token_prob: float = 0.0,
    v3: bool = False,
    judge_v3: bool = False,
    critic_model: Any = None,
    v3_tok: Any = None,
    critic_batch_size: int = 24,
    critic_defect_thresh: float = 0.30,
    critic_clean_min: float = 0.45,
    adv_gold_clean_min: float = 0.72,
    adv_gold_defect_max: float = 0.12,
    seed: int = 202601,
    prep_pool: InkPrepPool | None = None,
) -> tuple[float, dict[str, int]]:
    """Deterministic post-update evaluation on a fixed prompt + style subset."""
    ema_model.to(device)
    ema_model.eval()
    eval_enc = [_encode_rollout_prompt(p, tokenizer, ema_model.cfg.max_text_len, v3=v3) for p in eval_prompts]
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        st_list, meta_list = _generate_rollouts_chunked(
            ema_model,
            tokenizer,
            eval_enc,
            eval_zs,
            device,
            temperature=temperature,
            cfg_scale=cfg_scale,
        )
    ema_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows = [
        {"latex": eval_prompts[i], "strokes": st_list[i], "finished": meta_list[i]["finished"]}
        for i in range(len(eval_prompts))
    ]
    judge_model.to(device)
    verdicts = judge_rollouts_with_inktex(
        judge_model, judge_tok, rows, device,
        batch_size=judge_batch_size, min_token_prob=min_token_prob, judge_v3=judge_v3, prep_pool=prep_pool,
    )
    judge_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if critic_model is not None and v3_tok is not None:
        from v4.critic_v4 import score_rollouts_with_critic_v4

        critic_idxs = [i for i, (_ok, _pred, rsn) in enumerate(verdicts) if rsn in ("ok", "low_conf", "wrong_latex")]
        critic_model.to(device)
        c_scores = score_rollouts_with_critic_v4(
            critic_model, v3_tok, rows, critic_idxs, device, batch_size=critic_batch_size
        )
        critic_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        verdicts = apply_critic_v4_gating(
            verdicts,
            c_scores,
            defect_thresh=critic_defect_thresh,
            clean_min=critic_clean_min,
            adv_gold_clean_min=adv_gold_clean_min,
            adv_gold_defect_max=adv_gold_defect_max,
        )

    reasons = Counter(reason for _ok, _pred, reason in verdicts)
    pass_rate = reasons["ok"] / max(1, len(rows))
    return pass_rate, dict(reasons)


def _move_optimizer_state(optimizer: torch.optim.Optimizer, target_device: torch.device | str) -> None:
    """Keep AdamW state tensors colocated with `model` across CPU/GPU phase swaps & resume."""
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(target_device, non_blocking=False)


def _load_policy(path: Path, *, grad_checkpoint: bool) -> tuple[InkForgeModel, InkForgeTokenizer, bool]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    v3 = ckpt.get("arch") == "inkforge_v3" or ckpt.get("format") == "inkforge-checkpoint-v3"
    if v3:
        try:
            from inkforge.v3 import load_inkforge_checkpoint
        except ModuleNotFoundError as exc:
            if exc.name != "inkforge.v3":
                raise
            raise RuntimeError("Loading an InkForge v3 checkpoint requires the inkforge.v3 package") from exc
        del ckpt
        model, tokenizer, _ = load_inkforge_checkpoint(
            path, torch.device("cpu"), grad_checkpoint=grad_checkpoint, prefer_ema=True,
        )
        return model, tokenizer, True

    cfg = InkForgeConfig.from_dict(ckpt["config"])
    tokenizer = InkForgeTokenizer.from_dict(ckpt["tokenizer"])
    model = InkForgeModel(cfg, grad_checkpoint=grad_checkpoint)
    state_key = "ema_state_dict" if "ema_state_dict" in ckpt else "model_state_dict"
    model.load_state_dict(ckpt[state_key])
    return model, tokenizer, False


def _save_policy(
    path: Path, *, v3: bool, step: int, cfg: InkForgeConfig, tokenizer: InkForgeTokenizer,
    model: InkForgeModel, ema_model: InkForgeModel, optimizer: torch.optim.Optimizer, best_val: float,
) -> None:
    if not v3:
        save_checkpoint(path, step=step, cfg=cfg, tokenizer=tokenizer, model=model,
                        ema_model=ema_model, optimizer=optimizer, best_val=best_val)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "format": "inkforge-checkpoint-v3",
        "arch": "inkforge_v3",
        "step": step,
        "config": cfg.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_mdn": best_val,
    }, tmp)
    tmp.replace(path)


def _load_style_bank(init_ckpt: Path, style_dim: int, *, v3: bool, explicit: Path | None = None) -> np.ndarray:
    """Load writer styles; a v3 policy (or an explicit bank) must match, only v2 may fall back to the v2 bank or z=0."""
    path = explicit or init_ckpt.parent / "writer_styles.npz"
    strict = v3 or explicit is not None
    if not path.is_file():
        if strict:
            raise FileNotFoundError(f"Writer style bank not found: {path}. Pass --style-bank with a style_dim={style_dim} bank.")
        path = V2_FALLBACK_STYLE_BANK
    if path.is_file():
        with np.load(path) as bank:
            z_bank = bank["mu_bank"].astype(np.float32)
        if z_bank.ndim == 2 and len(z_bank) and z_bank.shape[1] == style_dim:
            print(f"[star-dpo] Loaded {len(z_bank)} writer styles from {path}", flush=True)
            return z_bank
        message = f"Writer style bank {path} has shape {z_bank.shape}, which does not match style_dim={style_dim}"
        if strict:
            raise ValueError(f"{message}. Pass a matching bank with --style-bank.")
        print(f"[star-dpo] {message}", flush=True)
    return np.zeros((1, style_dim), dtype=np.float32)


def run_star_dpo(args: argparse.Namespace) -> None:
    with InkPrepPool(getattr(args, "prep_workers", 0)) as prep_pool:
        _run_star_dpo(args, prep_pool)


def _run_star_dpo(args: argparse.Namespace, prep_pool: InkPrepPool) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load InkForge checkpoint
    model, tokenizer, v3 = _load_policy(args.init_ckpt, grad_checkpoint=args.grad_checkpoint)
    cfg = model.cfg
    z_bank = _load_style_bank(args.init_ckpt, cfg.style_dim, v3=v3, explicit=getattr(args, "style_bank", None))
    min_judge_prob = getattr(args, "min_judge_prob", 0.60)
    if not 0.0 <= min_judge_prob <= 1.0:
        raise ValueError("--min-judge-prob must be in [0, 1]")

    ema_model = copy.deepcopy(model)
    ema_model.grad_checkpoint = False
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ref_model = copy.deepcopy(model)
    ref_model.grad_checkpoint = False
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    print(
        f"[star-dpo] Loaded InkForge init={args.init_ckpt} ({model.parameter_count()/1e6:.2f}M params, "
        f"sigma_min={cfg.sigma_min})",
        flush=True,
    )

    # 2. Load frozen InkTeX judge (v2 or v3) on CPU (swapped to GPU strictly during judging phase!)
    judge_model, judge_tok, judge_v3 = _load_judge_checkpoint(args.judge_ckpt)
    judge_model.eval()
    for p in judge_model.parameters():
        p.requires_grad_(False)
    print(
        f"[star-dpo] Loaded frozen InkTeX {'v3' if judge_v3 else 'v2'} judge from {args.judge_ckpt}",
        flush=True,
    )

    # 2b. Optional InkForgeCriticV4 (breaks recognizer-generator echo chamber on GPU after judge parks on CPU!)
    critic_model = None
    v3_tok = None
    if getattr(args, "critic_v4_ckpt", None):
        from v4.critic_v4 import load_critic_v4

        critic_model, _ = load_critic_v4(args.critic_v4_ckpt, torch.device("cpu"))
        for p in critic_model.parameters():
            p.requires_grad_(False)
        if judge_v3:
            v3_tok = judge_tok
        else:
            from v3.tokenizer_v3 import LatexTokenizerV3

            v3_tok = LatexTokenizerV3.load(args.v3_tok)
        print(
            f"[star-dpo] Loaded InkForgeCriticV4 from {args.critic_v4_ckpt} "
            f"(defect>={args.critic_defect_thresh}, clean<{args.critic_clean_min}, "
            f"adv_gold>={args.adv_gold_clean_min}/{args.adv_gold_defect_max})",
            flush=True,
        )

    # 3. Replay dataset: STRICTLY real human samples (source_ids <= 5) with Stage-1 source weights!
    cache_dir = args.cache_dir or (DEFAULT_V3_CACHE_DIR if v3 else DEFAULT_V2_CACHE_DIR)
    full_train_ds = InkForgeDataset(
        cache_dir, split="train", cfg=cfg, augment=True, input_noise_std=0.010,
        brace_aug_prob=0.25 if v3 else 0.0,
        stroke_order_aug_prob=0.10 if v3 else 0.0,
        stroke_jitter_std=0.01 if v3 else 0.0,
    )
    real_indices = np.where(full_train_ds.source_ids <= 5)[0]
    if len(real_indices) == 0:
        raise ValueError(f"No real-human replay rows in {cache_dir}")
    real_weights = torch.from_numpy(full_train_ds.sample_weights[real_indices].astype(np.float64))
    replay_subset = Subset(full_train_ds, real_indices.tolist())
    replay_sampler = WeightedRandomSampler(
        weights=real_weights,
        num_samples=max(len(real_indices), args.rounds * args.max_updates_per_round * args.train_batch_size),
        replacement=True,
    )
    replay_loader = DataLoader(
        replay_subset,
        batch_size=args.train_batch_size,
        sampler=replay_sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=partial(collate_inkforge_batch, pad_id=cfg.pad_id),
    )
    replay_iter = iter(replay_loader)
    print(
        f"[star-dpo] Real-human replay pool: {len(real_indices):,} / {len(full_train_ds):,} rows (source_ids <= 5)",
        flush=True,
    )

    # 4. Build hard prompt pool (+ optional external 75k STEM prompt bank) + held-out fixed eval prompts
    prompt_pool = build_hard_prompt_pool(tokenizer, prompt_mode=args.prompt_mode, seed=args.seed)
    if getattr(args, "prompt_bank_jsonl", None) and args.prompt_bank_jsonl.is_file():
        bank_prompts = load_prompt_bank_jsonl(args.prompt_bank_jsonl, tokenizer, max_tokens=44, seed=args.seed + 17)
        # Mix ~75% targeted STEM prompt bank + ~25% curated hard structures
        mix_rng = random.Random(args.seed + 31)
        seen_mix: set[str] = set()
        merged_pool: list[str] = []
        n_curated_keep = max(len(bank_prompts) // 3, min(len(prompt_pool), 12000))
        for p in (*bank_prompts, *prompt_pool[:n_curated_keep]):
            if p not in seen_mix:
                seen_mix.add(p)
                merged_pool.append(p)
        mix_rng.shuffle(merged_pool)
        print(
            f"[star-dpo] Loaded {len(bank_prompts):,} single-line prompts from {args.prompt_bank_jsonl} "
            f"-> merged pool={len(merged_pool):,}",
            flush=True,
        )
        prompt_pool = merged_pool
    eval_count = min(128, max(16, len(prompt_pool) // 20))
    if args.prompt_mode == "weak_symbols":
        fixed_eval_prompts = list(prompt_pool[:eval_count])
    elif args.prompt_mode == "eos_roots_polish":
        try:
            from inkforge.v3.train_v3 import HARD_PREVIEW_PROMPTS
        except Exception:
            HARD_PREVIEW_PROMPTS = ()
        anchor_eval = [p for p in (*PREVIEW_PROMPTS, *HARD_PREVIEW_PROMPTS) if not tokenizer.has_unk(p)]
        seen_ev: set[str] = set()
        fixed_eval_prompts = []
        for p in (*anchor_eval, *prompt_pool[:eval_count]):
            if p not in seen_ev:
                seen_ev.add(p)
                fixed_eval_prompts.append(p)
            if len(fixed_eval_prompts) >= eval_count:
                break
    else:
        fixed_eval_prompts = list(PREVIEW_PROMPTS) + [p for p in prompt_pool[:eval_count] if p not in PREVIEW_PROMPTS]
        fixed_eval_prompts = fixed_eval_prompts[:eval_count]
    fixed_eval_set = set(fixed_eval_prompts)
    train_prompt_pool = [p for p in prompt_pool if p not in fixed_eval_set] or prompt_pool

    eval_rng = random.Random(args.seed + 777)
    fixed_eval_zs = np.zeros((len(fixed_eval_prompts), cfg.style_dim), dtype=np.float32)
    for i in range(len(fixed_eval_prompts)):
        if i % 2 == 1 and len(z_bank) > 0:
            fixed_eval_zs[i] = z_bank[eval_rng.randrange(len(z_bank))]
    print(
        f"[star-dpo] Train prompt pool: {len(train_prompt_pool):,} | Fixed eval prompts: {len(fixed_eval_prompts)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=0.01,
    )
    log_path = out_dir / "star_dpo_metrics.jsonl"
    state_path = out_dir / "star_dpo_state.json"
    rng = random.Random(args.seed)
    start_round = 1
    global_step = 0
    best_eval_pass = -1.0
    total_pref_or_star_updates = 0
    wrote_best = False

    # Automatic round-level resume if interrupted
    latest_ckpt_path = out_dir / "latest.pt"
    if state_path.is_file() and latest_ckpt_path.is_file():
        st_data = json.loads(state_path.read_text(encoding="utf-8"))
        lckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(lckpt["model_state_dict"])
        ema_model.load_state_dict(lckpt["ema_state_dict"])
        if "optimizer_state_dict" in lckpt:
            optimizer.load_state_dict(lckpt["optimizer_state_dict"])
        start_round = int(st_data.get("next_round", 1))
        # A fresh Random(seed) would replay round 1's prompts, styles and pair picks
        rng = random.Random(args.seed + 1_000_003 * start_round)
        torch.manual_seed(args.seed + 1_000_003 * start_round)
        np.random.seed((args.seed + 1_000_003 * start_round) % 2**32)
        global_step = int(st_data.get("global_step", 0))
        best_eval_pass = float(st_data.get("best_eval_pass", -1.0))
        total_pref_or_star_updates = int(st_data.get("total_pref_or_star_updates", 0))
        wrote_best = (out_dir / "best.pt").is_file() and total_pref_or_star_updates > 0
        print(
            f"[star-dpo] Resuming at round {start_round}/{args.rounds} "
            f"(global_step={global_step}, best_eval_pass={best_eval_pass*100:.1f}%)",
            flush=True,
        )
    else:
        base_pass, base_reasons = _evaluate_fixed_prompts(
            ema_model,
            judge_model,
            judge_tok,
            tokenizer,
            fixed_eval_prompts,
            fixed_eval_zs,
            device,
            temperature=args.rollout_temp,
            cfg_scale=args.cfg_scale,
            judge_batch_size=args.judge_batch_size,
            min_token_prob=min_judge_prob,
            v3=v3,
            judge_v3=judge_v3,
            critic_model=critic_model,
            v3_tok=v3_tok,
            critic_batch_size=args.critic_batch_size,
            prep_pool=prep_pool,
            critic_defect_thresh=args.critic_defect_thresh,
            critic_clean_min=args.critic_clean_min,
            adv_gold_clean_min=args.adv_gold_clean_min,
            adv_gold_defect_max=args.adv_gold_defect_max,
        )
        print(
            f"[star-dpo baseline eval] fixed_pass={base_pass*100:.1f}% | reasons={json.dumps(base_reasons)}",
            flush=True,
        )
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"round": 0, "global_step": 0, "eval_pass_rate": round(base_pass, 4), "eval_reasons": base_reasons}) + "\n")
        # The starting policy is the one to beat: best.pt must never be worse than --init-ckpt
        best_eval_pass, wrote_best = base_pass, True
        _save_policy(
            out_dir / "best.pt", v3=v3, step=0, cfg=cfg, tokenizer=tokenizer, model=model,
            ema_model=ema_model, optimizer=optimizer, best_val=-best_eval_pass,
        )

    for rd in range(start_round, args.rounds + 1):
        t_rd = time.perf_counter()
        rd_prompts = rng.sample(train_prompt_pool, min(args.prompts_per_round, len(train_prompt_pool)))

        # ---- Phase 1: Batched Rollout Generation (ema_model on GPU, SAME style_z per prompt!) ----
        ema_model.to(device)
        ema_model.eval()
        rollout_rows: list[dict[str, Any]] = []
        encoded_prompts = [_encode_rollout_prompt(p, tokenizer, cfg.max_text_len, v3=v3) for p in rd_prompts]
        k_roll = args.rollouts_per_prompt

        for start in range(0, len(rd_prompts), args.gen_batch_size):
            sub_p = rd_prompts[start : start + args.gen_batch_size]
            sub_enc = encoded_prompts[start : start + args.gen_batch_size]

            # Assign ONE shared style_z per prompt across all K rollouts so winner/loser pairs share exact style!
            prompt_zs = np.zeros((len(sub_p), cfg.style_dim), dtype=np.float32)
            for pi in range(len(sub_p)):
                if (start + pi) % 2 == 1 and len(z_bank) > 0:
                    prompt_zs[pi] = z_bank[rng.randrange(len(z_bank))]

            exp_p = [p for p in sub_p for _ in range(k_roll)]
            exp_enc = [e for e in sub_enc for _ in range(k_roll)]
            z_np = np.repeat(prompt_zs, k_roll, axis=0)

            strokes_list, meta_list = _generate_rollouts_chunked(
                ema_model,
                tokenizer,
                exp_enc,
                z_np,
                device,
                temperature=args.rollout_temp,
                cfg_scale=args.cfg_scale,
            )
            for i in range(len(exp_enc)):
                rollout_rows.append({
                    "prompt_idx": start + (i // k_roll),
                    "latex": exp_p[i],
                    "token_ids": exp_enc[i],
                    "style_z": z_np[i],
                    "strokes": strokes_list[i],
                    "finished": meta_list[i]["finished"],
                    "raw_trace": meta_list[i].get("raw_trace"),
                })

        # Park ema_model on CPU before moving InkTeX v2 judge onto GPU
        ema_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- Phase 2: InkTeX Automated Reward Judging ----
        judge_model.to(device)
        verdicts = judge_rollouts_with_inktex(
            judge_model, judge_tok, rollout_rows, device,
            batch_size=args.judge_batch_size, min_token_prob=min_judge_prob, judge_v3=judge_v3, prep_pool=prep_pool,
        )
        judge_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- Phase 2B: Optional InkForgeCriticV4 Echo-Chamber Gating & Adversarial Gold ----
        critic_scores: dict[int, tuple[float, float]] = {}
        if critic_model is not None and v3_tok is not None:
            from v4.critic_v4 import CRITIC_FORMAT, score_rollouts_with_critic_v4

            critic_idxs = [i for i, (_ok, _pred, rsn) in enumerate(verdicts) if rsn in ("ok", "low_conf", "wrong_latex")]
            critic_model.to(device)
            critic_scores = score_rollouts_with_critic_v4(
                critic_model, v3_tok, rollout_rows, critic_idxs, device, batch_size=args.critic_batch_size
            )
            critic_model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            verdicts = apply_critic_v4_gating(
                verdicts,
                critic_scores,
                defect_thresh=args.critic_defect_thresh,
                clean_min=args.critic_clean_min,
                adv_gold_clean_min=args.adv_gold_clean_min,
                adv_gold_defect_max=args.adv_gold_defect_max,
            )

        # Group winners (`reason=="ok"`) & losers (`wrong_latex`, `critic_echo_defect`, `hit_cap`) by prompt
        by_prompt: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        reason_counts: Counter[str] = Counter()
        adv_gold_batch: list[dict[str, Any]] = []
        for idx_r, (row, (ok, pred_tex, reason)) in enumerate(zip(rollout_rows, verdicts)):
            reason_counts[reason] += 1
            sc = critic_scores.get(idx_r)
            if sc is not None:
                row["critic_p_clean"] = sc[0]
                row["critic_p_defect"] = sc[1]
            row["judge_reason"] = reason
            w_list, l_list = by_prompt.setdefault(row["prompt_idx"], ([], []))
            if ok:
                w_list.append(row)
            elif reason == "adv_gold":
                # Crisp handwriting that tripped InkTeX -> harvest for InkTeX v4 instead of penalizing InkForge!
                if getattr(args, "adv_gold_out", None):
                    strokes = [np.asarray(s, dtype=np.float32).round(3).tolist() for s in row["strokes"]]
                    adv_gold_batch.append({
                        # The shard packer and the VLM auditor both look rows up by id. The ink hash keeps ids
                        # apart when a round interrupted after harvesting is run again with other rollouts.
                        "id": f"star_dpo:{out_dir.name}:r{rd}:{idx_r}:{hashlib.sha1(json.dumps(strokes).encode()).hexdigest()[:10]}",
                        "round": rd,
                        "latex": row["latex"],
                        "inktex_pred": pred_tex,
                        "p_clean": round(sc[0], 4) if sc else None,
                        "p_defect": round(sc[1], 4) if sc else None,
                        # Only the local critic vouches for this row, so it needs a VLM audit before use as gold.
                        # Rows without `critic_format` were harvested by a critic trained before the padding-mask fix
                        # (4,159 in inkforge_v4_star_dpo/harvested_adv_gold.jsonl) and need the same re-audit.
                        "vlm_verified": False,
                        "critic_format": CRITIC_FORMAT,
                        "strokes": strokes,
                    })
            elif reason in ("wrong_latex", "critic_echo_defect", "hit_cap"):
                l_list.append(row)

        if adv_gold_batch and getattr(args, "adv_gold_out", None):
            args.adv_gold_out.parent.mkdir(parents=True, exist_ok=True)
            with args.adv_gold_out.open("a", encoding="utf-8") as af:
                for rec_ag in adv_gold_batch:
                    af.write(json.dumps(rec_ag, ensure_ascii=False) + "\n")

        star_winners: list[dict[str, Any]] = []
        dpo_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        prompts_with_win = 0
        for _pidx, (ws, ls) in by_prompt.items():
            if not ws:
                continue
            prompts_with_win += 1
            # Prefer cleanest human-like winners when Critic v4 scores are available
            if critic_model is not None:
                ws.sort(key=lambda r: float(r.get("critic_p_clean", 0.5)) - float(r.get("critic_p_defect", 0.0)), reverse=True)
            ls_echo = [l for l in ls if l.get("judge_reason") == "critic_echo_defect"]
            ls_cap = [l for l in ls if not l["finished"]]
            ls_wrong = [l for l in ls if l["finished"] and l.get("judge_reason") != "critic_echo_defect"]
            for w in ws[:2]:
                item_w = raw_trace_to_inkforge_item(w["raw_trace"], w["token_ids"], w["style_z"])
                if item_w is not None:
                    star_winners.append(item_w)
                    if ls:
                        u = rng.random()
                        if ls_echo and (u < 0.50 or (not ls_cap and not ls_wrong)):
                            l_cand = rng.choice(ls_echo)
                        elif ls_cap and (not ls_wrong or u < 0.75):
                            l_cand = rng.choice(ls_cap)
                        else:
                            l_cand = rng.choice(ls_wrong or ls)
                        raw_l = l_cand["raw_trace"]
                        # Trim runaway hit_cap loser length to at most winner_len + 96 steps for balanced DPO margins
                        if raw_l is not None and not l_cand["finished"]:
                            max_l_steps = min(len(raw_l["target_pen"]), len(item_w["target_pen"]) + 96)
                            raw_l = {k: v[:max_l_steps] for k, v in raw_l.items()}
                        item_l = raw_trace_to_inkforge_item(raw_l, l_cand["token_ids"], l_cand["style_z"])
                        if item_l is not None:
                            dpo_pairs.append((item_w, item_l))

        total_pass = reason_counts["ok"]
        pass_rate = total_pass / max(1, len(rollout_rows))
        prompt_solve_rate = prompts_with_win / max(1, len(rd_prompts))
        print(
            f"[star-dpo round {rd}/{args.rounds}] rollout_pass={pass_rate*100:.1f}% "
            f"({total_pass}/{len(rollout_rows)}) | prompt_pass@{k_roll}={prompt_solve_rate*100:.1f}% "
            f"| winners={len(star_winners)} | dpo_pairs={len(dpo_pairs)} "
            f"| reasons={json.dumps(dict(reason_counts))} ({time.perf_counter()-t_rd:.1f}s)",
            flush=True,
        )
        if not dpo_pairs and not star_winners:
            print(f"[star-dpo round {rd}] no verified rollouts found, skipping update.", flush=True)
            continue

        # ---- Phase 3: Deterministic STaR + DPO + Real-Human Replay Updates ----
        # Keep ema_model parked on CPU and call .backward() SEQUENTIALLY per loss term so:
        #   1) Each checkpointed backward runs under the EXACT same train/eval mode as its forward
        #      (prevents PyTorch grad_checkpoint CheckpointError on dropout masks!).
        #   2) Only ONE autograd graph is resident on GPU at any time (peak VRAM < 6 GiB on 4070 Ti!).
        model.to(device)
        _move_optimizer_state(optimizer, device)
        ref_model.to(device)
        ref_model.eval()

        rng.shuffle(dpo_pairs)
        rng.shuffle(star_winners)
        dpo_loss_sum = 0.0
        dpo_acc_sum = 0.0
        dpo_margin_sum = 0.0
        dpo_count = 0
        sft_loss_sum = 0.0
        replay_loss_sum = 0.0
        n_updates = 0
        t_p3 = time.perf_counter()

        bs = args.train_batch_size
        n_batches = min(
            max(len(dpo_pairs) // max(1, bs), len(star_winners) // max(1, bs), 1),
            args.max_updates_per_round,
        )
        for bi in range(n_batches):
            optimizer.zero_grad(set_to_none=True)

            # 3a. DPO preference loss (model.eval() -> dropout OFF, exact 0.0 margin vs ref at init!)
            model.eval()
            dpo_pen_w = float(getattr(args, "dpo_pen_weight", 1.0))
            if dpo_pairs:
                sub_pairs = [dpo_pairs[(bi * bs + j) % len(dpo_pairs)] for j in range(min(bs, len(dpo_pairs)))]
                bw = {k: v.to(device, non_blocking=True) for k, v in collate_rollout_items([p[0] for p in sub_pairs], cfg.pad_id).items()}
                bl = {k: v.to(device, non_blocking=True) for k, v in collate_rollout_items([p[1] for p in sub_pairs], cfg.pad_id).items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lp_w = model.sequence_log_prob(**bw, pen_weight=dpo_pen_w, length_normalize=False, mask_illegal_eos=True)
                    lp_l = model.sequence_log_prob(**bl, pen_weight=dpo_pen_w, length_normalize=False, mask_illegal_eos=True)
                    with torch.no_grad():
                        ref_w = ref_model.sequence_log_prob(**bw, pen_weight=dpo_pen_w, length_normalize=False, mask_illegal_eos=True)
                        ref_l = ref_model.sequence_log_prob(**bl, pen_weight=dpo_pen_w, length_normalize=False, mask_illegal_eos=True)
                raw_margin = (lp_w - ref_w) - (lp_l - ref_l)
                logits_dpo = args.dpo_beta * raw_margin
                dpo_loss = -F.logsigmoid(logits_dpo).mean()
                dpo_loss.backward()
                dpo_loss_sum += float(dpo_loss.item())
                dpo_acc_sum += float((logits_dpo > 0).float().mean().item())
                dpo_margin_sum += float(raw_margin.mean().item())
                dpo_count += 1
                del bw, bl, lp_w, lp_l, ref_w, ref_l, raw_margin, logits_dpo, dpo_loss

            # 3b. STaR SFT loss on verified winners (model.eval() -> matches forward mode during backward!)
            if star_winners:
                sub_wins = [star_winners[(bi * bs + j) % len(star_winners)] for j in range(min(bs, len(star_winners)))]
                bsft = {k: v.to(device, non_blocking=True) for k, v in collate_rollout_items(sub_wins, cfg.pad_id).items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lp_sft = model.sequence_log_prob(**bsft, pen_weight=1.0, length_normalize=True, mask_illegal_eos=True)
                sft_loss = -lp_sft.mean()
                (args.sft_weight * sft_loss).backward()
                sft_loss_sum += float(sft_loss.item())
                del bsft, lp_sft, sft_loss

            # 3c. Strictly real-human replay anchor (model.train() for BOTH forward AND backward!)
            model.train()
            try:
                rep_batch = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                rep_batch = next(replay_iter)
            rep_batch = {k: v.to(device, non_blocking=True) for k, v in rep_batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rep_out = model.compute_loss(
                    token_ids=rep_batch["token_ids"],
                    stroke_inputs=rep_batch["stroke_inputs"],
                    target_dx=rep_batch["target_dx"],
                    target_dy=rep_batch["target_dy"],
                    target_pen=rep_batch["target_pen"],
                    stroke_mask=rep_batch["stroke_mask"],
                    style_points=rep_batch["style_points"],
                    style_aspect=rep_batch["style_aspect"],
                    style_mask=rep_batch["style_mask"],
                    text_drop_prob=0.10,
                )
                rep_loss = rep_out["loss"]
            (args.replay_weight * rep_loss).backward()
            replay_loss_sum += float(rep_loss.item())
            del rep_batch, rep_out, rep_loss

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            # Update CPU-resident ema_model directly without holding a 3rd model copy on GPU
            ema_decay = float(getattr(args, "ema_decay", 0.995))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data.detach().cpu(), alpha=1.0 - ema_decay)
                for b_ema, b_src in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b_src.detach().cpu())
            n_updates += 1
            total_pref_or_star_updates += 1

            if n_updates == 1 or n_updates % 25 == 0 or n_updates == n_batches:
                vram_gb = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                dpo_denom = max(1, dpo_count)
                print(
                    f"  [round {rd} upd {n_updates:3d}/{n_batches}] "
                    f"dpo={dpo_loss_sum/dpo_denom:.4f} dpo_acc={dpo_acc_sum/dpo_denom*100:.1f}% "
                    f"margin={dpo_margin_sum/dpo_denom:+.2f} "
                    f"sft={sft_loss_sum/n_updates:.4f} "
                    f"rep={replay_loss_sum/n_updates:.4f} vram={vram_gb:.2f}GiB "
                    f"({time.perf_counter()-t_p3:.1f}s)",
                    flush=True,
                )

        # Park train models & optimizer states on CPU before post-update fixed eval (zero GPU overlap with judge!)
        model.to("cpu")
        _move_optimizer_state(optimizer, "cpu")
        ref_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- Phase 4: Post-update Fixed Eval & Checkpointing ----
        eval_pass, eval_reasons = _evaluate_fixed_prompts(
            ema_model,
            judge_model,
            judge_tok,
            tokenizer,
            fixed_eval_prompts,
            fixed_eval_zs,
            device,
            temperature=args.rollout_temp,
            cfg_scale=args.cfg_scale,
            judge_batch_size=args.judge_batch_size,
            min_token_prob=min_judge_prob,
            v3=v3,
            judge_v3=judge_v3,
            critic_model=critic_model,
            v3_tok=v3_tok,
            critic_batch_size=args.critic_batch_size,
            prep_pool=prep_pool,
            critic_defect_thresh=args.critic_defect_thresh,
            critic_clean_min=args.critic_clean_min,
            adv_gold_clean_min=args.adv_gold_clean_min,
            adv_gold_defect_max=args.adv_gold_defect_max,
        )

        # Render previews from updated EMA on GPU, then save checkpoints
        ema_model.to(device)
        render_preview_sheets(
            ema_model, tokenizer, full_train_ds, out_dir, global_step, device, cfg_scale=args.cfg_scale
        )
        ema_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        _save_policy(
            out_dir / f"round_{rd:02d}.pt",
            v3=v3,
            step=global_step,
            cfg=cfg,
            tokenizer=tokenizer,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            best_val=-eval_pass,
        )
        improved = (not wrote_best) or (eval_pass > best_eval_pass)
        if improved:
            best_eval_pass = eval_pass
            _save_policy(
                out_dir / "best.pt",
                v3=v3,
                step=global_step,
                cfg=cfg,
                tokenizer=tokenizer,
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                best_val=-best_eval_pass,
            )
            wrote_best = True
        _save_policy(
            out_dir / "latest.pt",
            v3=v3,
            step=global_step,
            cfg=cfg,
            tokenizer=tokenizer,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            best_val=-best_eval_pass,
        )
        state_path.write_text(
            json.dumps({
                "next_round": rd + 1,
                "global_step": global_step,
                "best_eval_pass": best_eval_pass,
                "total_pref_or_star_updates": total_pref_or_star_updates,
            }, indent=2),
            encoding="utf-8",
        )

        rec = {
            "round": rd,
            "global_step": global_step,
            "rollout_pass_rate": round(pass_rate, 4),
            "prompt_pass_at_k": round(prompt_solve_rate, 4),
            "eval_pass_rate": round(eval_pass, 4),
            "best_eval_pass": round(best_eval_pass, 4),
            "eval_reasons": eval_reasons,
            "rollout_reasons": dict(reason_counts),
            "winners": len(star_winners),
            "dpo_pairs": len(dpo_pairs),
            "updates": n_updates,
            "dpo_loss": round(dpo_loss_sum / max(1, dpo_count), 4),
            "dpo_acc": round(dpo_acc_sum / max(1, dpo_count), 4),
            "dpo_margin": round(dpo_margin_sum / max(1, dpo_count), 4),
            "sft_loss": round(sft_loss_sum / max(1, n_updates), 4),
            "replay_loss": round(replay_loss_sum / max(1, n_updates), 4),
            "elapsed_s": round(time.perf_counter() - t_rd, 1),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[star-dpo round {rd} done] {json.dumps(rec)}", flush=True)

    if total_pref_or_star_updates == 0 or not (out_dir / "best.pt").is_file():
        raise RuntimeError(
            f"[star-dpo] FAILED: completed {args.rounds} rounds with {total_pref_or_star_updates} preference/winner updates "
            f"and best.pt exists={(out_dir / 'best.pt').is_file()}"
        )

    print(
        f"[star-dpo] Finished {args.rounds} rounds ({total_pref_or_star_updates} updates, "
        f"best_eval_pass={best_eval_pass*100:.1f}%) -> {out_dir / 'best.pt'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="InkTeX-guided STaR + DPO post-training for InkForge")
    parser.add_argument("--init-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--style-bank", type=Path, default=None, help="Writer styles .npz (default: writer_styles.npz beside --init-ckpt)")
    parser.add_argument("--cache-dir", type=Path, help="Replay cache (defaults to the checkpoint's version)")
    parser.add_argument("--judge-ckpt", type=Path, default=DEFAULT_INKTEX_V2_CKPT)
    parser.add_argument("--critic-v4-ckpt", type=Path, default=None, help="Optional InkForgeCriticV4 checkpoint for echo-chamber gating")
    parser.add_argument("--v3-tok", type=Path, default=Path(r"E:\math-recogniser-training\v4-shards\tokenizer_v3.json"), help="v3 tokenizer path when using critic-v4 with a v2 judge")
    parser.add_argument("--critic-batch-size", type=int, default=24)
    parser.add_argument("--critic-defect-thresh", type=float, default=0.30, help="Demote InkTeX-ok rollout to echo_defect if raw p_defect >= thresh (raw scale: 2x defect class weight, 0.30 is a true ~0.18)")
    parser.add_argument("--critic-clean-min", type=float, default=0.45, help="Demote InkTeX-ok rollout to echo_defect if P(clean) < min")
    parser.add_argument("--adv-gold-clean-min", type=float, default=0.72, help="Harvest InkTeX-wrong rollout as adv_gold if P(clean) >= min")
    parser.add_argument("--adv-gold-defect-max", type=float, default=0.12, help="Harvest InkTeX-wrong rollout as adv_gold if raw p_defect <= max (raw scale: 0.12 is a true ~0.06)")
    parser.add_argument("--adv-gold-out", type=Path, default=None, help="Optional JSONL path to append harvested Adversarial Gold rollouts")
    parser.add_argument("--prompt-bank-jsonl", type=Path, default=None, help="Optional curated JSONL prompt bank (e.g. targeted_stem_prompts_75k.jsonl)")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--prompts-per-round", type=int, default=1200)
    parser.add_argument("--rollouts-per-prompt", type=int, default=6)
    parser.add_argument("--gen-batch-size", type=int, default=1200, help="Prompts whose rollouts are length-sorted together")
    parser.add_argument("--judge-batch-size", type=int, default=32)
    parser.add_argument("--prep-workers", type=int, default=4, help="CPU processes for judge raster + stroke chunks (0 = in-process)")
    parser.add_argument("--min-judge-prob", type=float, default=0.60, help="Minimum decoded token probability for an exact match")
    parser.add_argument("--train-batch-size", type=int, default=12)
    parser.add_argument("--max-updates-per-round", type=int, default=200)
    parser.add_argument("--rollout-temp", type=float, default=0.45)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--dpo-beta", type=float, default=0.003)
    parser.add_argument("--dpo-pen-weight", type=float, default=1.0, help="Pen/EOS log-prob multiplier inside DPO")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--sft-weight", type=float, default=0.25)
    parser.add_argument("--replay-weight", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--prompt-mode", choices=("mixed", "weak_symbols", "eos_roots_polish"), default="mixed")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_star_dpo(args)


if __name__ == "__main__":
    main()
