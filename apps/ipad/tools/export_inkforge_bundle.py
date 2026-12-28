"""Export InkForge v3 handwriting + learned pen timing to an ONNX bundle for the iPad tutor. CPU only.

The bundle holds three graphs plus a manifest:

    inkforge_text.onnx   token ids -> text memory, per-layer cross-attention K/V, token anchors
    inkforge_step.onnx   one autoregressive decoder step with classifier-free guidance
    ink_timing.onnx      single-pass pen timing model (log-ms mean / log-sigma per resampled point)
    inkforge_manifest.json

The step graph never copies the self-attention cache. It reads `past_k/past_v` [layers, rows, heads, S, hd]
(slots >= `offset` are ignored) and returns only this step's `new_k/new_v` [layers, rows, heads, 1, hd]; the
app writes them into its own buffer at `offset`. Every output is checked against the PyTorch model, including
a 24-step rollout fed from the ONNX outputs.

    python export_inkforge_bundle.py --out E:/math-recogniser-training/inkforge_ipad_export/inkforge-ipad-bundle
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # never touch the GPU (training runs share this machine)

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DEFAULT_ML = str(Path(__file__).resolve().parents[3] / "ml")
DEFAULT_GEN = r"E:\math-recogniser-training\inkforge_v3_spelled_ft\best.pt"
DEFAULT_TIMING = r"E:\math-recogniser-training\inkforge_timing\inkforge_timing.pt"
DEFAULT_NEAT = r"E:\math-recogniser-training\inkforge_ipad_export\neat_style.npy"


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--inktex-ml", default=DEFAULT_ML, help="inktex/ml checkout (needs the spelled tokenizer)")
    p.add_argument("--generator", default=DEFAULT_GEN)
    p.add_argument("--timing", default=DEFAULT_TIMING)
    p.add_argument("--neat-style", default=DEFAULT_NEAT)
    p.add_argument("--out", required=True)
    p.add_argument("--fp16-weights", action=argparse.BooleanOptionalAction, default=True,
                   help="store large weights as fp16 (ONNX Runtime folds them back to fp32 at load)")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


ARGS = _args()
sys.path.insert(0, ARGS.inktex_ml)

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

torch.set_num_threads(ARGS.threads)
assert not torch.cuda.is_available(), "export must run on CPU only"

from inkforge.generate_overnight import _load_generator_checkpoint  # noqa: E402
from inkforge.model import apply_rope  # noqa: E402
try:
    from inkforge import timing as T  # noqa: E402
except ImportError:  # checkout predates the timing model: load it from this repo's copy
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "inkforge_timing", Path(__file__).resolve().parents[3] / "ml" / "inkforge" / "timing.py")
    T = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(T)

NEG = -1.0e4  # additive mask; finite so fp16 graph rewrites can never produce NaN


# =========================================================================== wrappers
class TextGraph(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, token_ids: torch.Tensor):
        m = self.m
        memory, pad = m.encode_memory(token_ids)
        ks, vs = zip(*(blk.project_cross_kv(memory) for blk in m.dec_blocks))
        spatial = (m.token_roles[token_ids].ne(0) & ~pad).any(dim=-1).float()
        end = (~pad).sum(dim=-1, keepdim=True).float().sub(1).clamp_min(1)
        anchors = m.token_anchors(memory).float().tanh()
        return torch.stack(ks), torch.stack(vs), anchors, end, spatial, pad.float()


class StepGraph(nn.Module):
    """One InkForge v3 decoder step for `rows = 2 * B` (B conditioned rows then B unconditioned rows)."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("rope_cos", m.dec_rope.cos_cached.clone(), persistent=False)
        self.register_buffer("rope_sin", m.dec_rope.sin_cached.clone(), persistent=False)

    def forward(self, feat, offset, low, high, start, lift_prev, cursor, past_k, past_v, cross_k, cross_v,
                anchors, text_end, spatial, pad_mask, style_z, cfg_scale):
        m, cfg = self.m, self.m.cfg
        rows = feat.shape[0]
        xy = feat[..., 2:4]
        low = torch.minimum(low, xy)
        high = torch.maximum(high, xy)
        start = torch.where(lift_prev > 0.5, xy, start)
        lift = (feat[..., 5:6] > 0.5).float()
        # InkForgeV3Model._canvas, with asinh written out (no ONNX op for it in opset 17)
        scale = torch.tensor([cfg.abs_x_clip, cfg.abs_y_clip], dtype=torch.float32)
        center = (high + low) * 0.5
        rel_canvas = (xy - center) / ((high - low) * 0.5).clamp_min(0.5)
        d = xy - start
        asinh = torch.sign(d) * torch.log(d.abs() + torch.sqrt(d * d + 1.0))
        canvas = torch.cat([low / scale, high / scale, asinh, rel_canvas], dim=-1)
        x = m.stroke_in(feat) + m.canvas_in(canvas)
        cos = self.rope_cos.index_select(0, offset)
        sin = self.rope_sin.index_select(0, offset)

        # cross-attention bias (InkForgeV3Model._cross_bias, cached-cursor branch)
        speed = F.softplus(m.cursor_speed(feat).squeeze(-1)) / math.log(2.0)          # [R,1]
        advance = speed * (text_end / 160) + cursor                                   # [R,1]
        L = anchors.shape[1]
        positions = torch.arange(L, dtype=torch.float32)
        distance = torch.minimum(advance, text_end)[:, :, None] - positions           # [R,1,L]
        width = (text_end * 0.12).clamp_min(0.85).unsqueeze(-1)                       # [R,1,1]
        strength = m.cursor_gate.clamp(0, 2) * torch.where(spatial > 0.5, 0.25, 1.0)  # [R]
        monotonic = -(distance / width).square().log1p() * strength[:, None, None]
        relative = canvas[..., -2:]                                                   # [R,1,2]
        spatial_b = -(relative[:, :, None] - anchors[:, None, :]).square().sum(dim=-1) * m.anchor_gate.tanh()
        n = cfg.n_heads // 2
        bias = torch.stack((monotonic, spatial_b), dim=1)                             # [R,2,1,L]
        bias = bias + pad_mask[:, None, None, :] * NEG
        bias = bias.repeat_interleave(n, dim=1)                                       # [R,H,1,L]

        S = past_k.shape[3]
        past_bias = (torch.arange(S) >= offset).float() * NEG                         # [S]
        heads, hd = cfg.n_heads, cfg.d_model // cfg.n_heads
        scale = hd ** -0.5
        new_ks, new_vs = [], []
        for i, blk in enumerate(m.dec_blocks):
            g1, b1, g3, b3 = blk.style_film(style_z).unsqueeze(1).chunk(4, dim=-1)
            q, k, v = blk.qkv(blk.norm1(x) * (1.0 + g1) + b1).chunk(3, dim=-1)
            q = apply_rope(q.view(rows, 1, heads, hd).transpose(1, 2), cos, sin)
            k = apply_rope(k.view(rows, 1, heads, hd).transpose(1, 2), cos, sin)
            v = v.view(rows, 1, heads, hd).transpose(1, 2)
            new_ks.append(k)
            new_vs.append(v)
            s_past = (q @ past_k[i].transpose(-2, -1)) * scale + past_bias            # [R,H,1,S]
            s_new = (q * k).sum(-1, keepdim=True) * scale                             # [R,H,1,1]
            p = torch.cat((s_past, s_new), dim=-1).softmax(-1)
            y = p[..., :S] @ past_v[i] + p[..., S:] * v
            x = x + blk.out1(y.transpose(1, 2).reshape(rows, 1, -1))
            q2 = blk.q_cross(blk.norm2(x)).view(rows, 1, heads, hd).transpose(1, 2)
            p2 = ((q2 @ cross_k[i].transpose(-2, -1)) * scale + bias).softmax(-1)
            y2 = p2 @ cross_v[i]
            x = x + blk.out2(y2.transpose(1, 2).reshape(rows, 1, -1))
            x = x + blk.ff(blk.norm3(x) * (1.0 + g3) + b3)
        hidden = m.dec_norm(x)[:, 0]                                                  # [R,D]
        half = rows // 2
        cond, unc = hidden[:half], hidden[half:]
        geom = m.mdn_head(cond + (cfg_scale - 1.0) * (cond - unc))                    # [B, 6M+3]
        return (geom, torch.stack(new_ks), torch.stack(new_vs), low, high, start, lift, advance)


class TimingGraph(nn.Module):
    """InkTimingModel.forward with the encoder written out: nn.MultiheadAttention traces its reshapes with the
    example length baked in, so the exported graph would only accept that one point count."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, feats, kinds):
        m = self.m
        n = feats.shape[1]
        x = m.inp(feats) + m.kind_embed(kinds) + m.pos_embed(torch.arange(n))[None]
        for layer in m.encoder.layers:
            sa = layer.self_attn
            heads = sa.num_heads
            d = x.shape[-1]
            hd = d // heads
            q, k, v = F.linear(layer.norm1(x), sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            q = q.reshape(1, -1, heads, hd).transpose(1, 2)
            k = k.reshape(1, -1, heads, hd).transpose(1, 2)
            v = v.reshape(1, -1, heads, hd).transpose(1, 2)
            att = ((q @ k.transpose(-2, -1)) * hd ** -0.5).softmax(-1) @ v
            x = x + sa.out_proj(att.transpose(1, 2).reshape(1, -1, d))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        out = m.head(m.norm(x))
        lift = kinds.eq(T.KIND_LIFT)
        mu = torch.where(lift, out[..., 2], out[..., 0])
        log_sigma = torch.where(lift, out[..., 3], out[..., 1]).clamp(-4.0, 1.5)
        return mu, log_sigma


# =========================================================================== helpers
def _fp16_weights(path: Path, min_elems: int = 4096) -> None:
    """Store big float initializers as fp16 behind a Cast; ORT constant-folds the Cast at session load."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path), load_external_data=True)
    g = model.graph
    casts, new_inits = [], []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems:
            arr = numpy_helper.to_array(init).astype(np.float16)
            h = numpy_helper.from_array(arr, init.name + "__fp16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = ARGS.threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _check(name: str, ref, got, tol: float):
    ref = ref.detach().float().numpy() if torch.is_tensor(ref) else np.asarray(ref, np.float32)
    err = float(np.max(np.abs(ref - got))) if ref.size else 0.0
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    ok = err <= tol * max(1.0, scale)
    print(f"  {'ok ' if ok else 'BAD'} {name:<12} max|diff|={err:.2e}  (max|ref|={scale:.2e})")
    if not ok:
        raise SystemExit(f"parity failure in {name}")


# =========================================================================== main
def main() -> None:
    out = Path(ARGS.out)
    out.mkdir(parents=True, exist_ok=True)
    gen, tok, payload = _load_generator_checkpoint(Path(ARGS.generator), torch.device("cpu"))
    gen = gen.float().eval()
    cfg = gen.cfg
    assert type(gen).__name__ == "InkForgeV3Model", type(gen).__name__
    heads, hd, NL = cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.dec_layers
    print(f"[export] InkForge v3: {sum(p.numel() for p in gen.parameters()) / 1e6:.1f}M params, "
          f"{NL} layers, d={cfg.d_model}, vocab={len(tok)}, spell={tok.spell_functions}")

    # ---------------------------------------------------------------- text graph
    text_path = out / "inkforge_text.onnx"
    enc = [tok.encode(r"\frac{\partial}{\partial y}(-y^{2})"), tok.encode(r"\text{minus}")]
    width = max(len(e) for e in enc)
    ids = torch.tensor([e + [tok.pad_id] * (width - len(e)) for e in enc])
    uncond = gen._make_uncond_tokens(ids)
    ids_run = torch.cat((ids, uncond))
    text = TextGraph(gen).eval()
    with torch.no_grad():
        torch.onnx.export(text, (ids_run,), str(text_path), dynamo=False, opset_version=17,
                          input_names=["token_ids"],
                          output_names=["cross_k", "cross_v", "anchors", "text_end", "spatial", "pad_mask"],
                          dynamic_axes={"token_ids": {0: "rows", 1: "L"}, "cross_k": {1: "rows", 3: "L"},
                                        "cross_v": {1: "rows", 3: "L"}, "anchors": {0: "rows", 1: "L"},
                                        "text_end": {0: "rows"}, "spatial": {0: "rows"},
                                        "pad_mask": {0: "rows", 1: "L"}})

    # ---------------------------------------------------------------- step graph
    step_path = out / "inkforge_step.onnx"
    R, S, Lt = ids_run.shape[0], 64, ids_run.shape[1]
    step = StepGraph(gen).eval()
    with torch.no_grad():
        ck, cv, anchors, end, spatial, pad = text(ids_run)
    z = torch.from_numpy(np.load(ARGS.neat_style).astype(np.float32)).view(1, -1).expand(R, -1).contiguous()
    feat0 = torch.zeros(R, 1, 7)
    feat0[..., 6] = 1
    dummy = (feat0, torch.tensor([0]), torch.zeros(R, 1, 2), torch.zeros(R, 1, 2), torch.zeros(R, 1, 2),
             torch.zeros(R, 1, 1), torch.zeros(R, 1), torch.zeros(NL, R, heads, S, hd),
             torch.zeros(NL, R, heads, S, hd), ck, cv, anchors, end, spatial, pad, z, torch.tensor([1.5]))
    names_in = ["feat", "offset", "low", "high", "start", "lift_prev", "cursor", "past_k", "past_v", "cross_k",
                "cross_v", "anchors", "text_end", "spatial", "pad_mask", "style_z", "cfg_scale"]
    names_out = ["geom", "new_k", "new_v", "low_out", "high_out", "start_out", "lift_out", "cursor_out"]
    dyn = {"feat": {0: "rows"}, "low": {0: "rows"}, "high": {0: "rows"}, "start": {0: "rows"},
           "lift_prev": {0: "rows"}, "cursor": {0: "rows"}, "past_k": {1: "rows", 3: "S"},
           "past_v": {1: "rows", 3: "S"}, "cross_k": {1: "rows", 3: "L"}, "cross_v": {1: "rows", 3: "L"},
           "anchors": {0: "rows", 1: "L"}, "text_end": {0: "rows"}, "spatial": {0: "rows"},
           "pad_mask": {0: "rows", 1: "L"}, "style_z": {0: "rows"}, "geom": {0: "B"},
           "new_k": {1: "rows"}, "new_v": {1: "rows"}, "low_out": {0: "rows"}, "high_out": {0: "rows"},
           "start_out": {0: "rows"}, "lift_out": {0: "rows"}, "cursor_out": {0: "rows"}}
    with torch.no_grad():
        torch.onnx.export(step, dummy, str(step_path), dynamo=False, opset_version=17,
                          input_names=names_in, output_names=names_out, dynamic_axes=dyn)

    # ---------------------------------------------------------------- timing graph
    timing_path = out / "ink_timing.onnx"
    tm = T.load_timing_model(ARGS.timing, "cpu").eval()
    rng = np.random.default_rng(0)
    demo = [np.cumsum(rng.normal(0, 0.1, (40, 2)), 0), np.cumsum(rng.normal(0, 0.1, (25, 2)), 0) + [1.5, 0]]
    norm, _, _, _ = T.normalize_strokes(demo)
    rs, _ = T.resample(norm)
    f_np, k_np = T.point_features(rs)
    # grad mode stays on here: under no_grad nn.TransformerEncoder takes its fused fast path, which has no ONNX op
    if True:
        torch.onnx.export(TimingGraph(tm).eval(), (torch.from_numpy(f_np)[None], torch.from_numpy(k_np)[None]),
                          str(timing_path), dynamo=False, opset_version=17, input_names=["feats", "kinds"],
                          output_names=["mu", "log_sigma"],
                          dynamic_axes={"feats": {1: "N"}, "kinds": {1: "N"}, "mu": {1: "N"}, "log_sigma": {1: "N"}})

    if ARGS.fp16_weights:
        for pth in (text_path, step_path, timing_path):
            _fp16_weights(pth)
        # parity is measured against the fp16-rounded weights the bundle actually ships
        for mod in (gen, tm):
            with torch.no_grad():
                for prm in mod.parameters():
                    if prm.numel() >= 4096:
                        prm.copy_(prm.half().float())

    # ---------------------------------------------------------------- parity
    print("[export] parity vs PyTorch (CPU):")
    s_text, s_step, s_time = _session(text_path), _session(step_path), _session(timing_path)
    with torch.no_grad():
        ck, cv, anchors, end, spatial, pad = text(ids_run)
    o = s_text.run(None, {"token_ids": ids_run.numpy()})
    for nm, ref, got in zip(["cross_k", "cross_v", "anchors", "text_end", "spatial", "pad_mask"],
                            (ck, cv, anchors, end, spatial, pad), o):
        _check(nm, ref, got, 2e-3)
    # a different batch size and text length than the export example
    enc2 = [tok.encode(s) for s in (r"\text{where}", r"\sqrt{x^{2}+1}", r"\sin(3x)=\frac{a}{b}+c")]
    w2 = max(len(e) for e in enc2)
    ids2 = torch.tensor([e + [tok.pad_id] * (w2 - len(e)) for e in enc2])
    with torch.no_grad():
        ref2 = text(ids2)
    for nm, ref, got in zip(["cross_k_b3", "anchors_b3"], (ref2[0], ref2[2]),
                            [s_text.run(None, {"token_ids": ids2.numpy()})[i] for i in (0, 2)]):
        _check(nm, ref, got, 2e-3)

    # rollout: reference = the model's own cached decode (_decode_step), ONNX fed back from its own outputs
    B = ids.shape[0]
    S_roll = 32
    cache = gen._make_cache(ids_run, z, S_roll)
    st = {"low": np.zeros((R, 1, 2), np.float32), "high": np.zeros((R, 1, 2), np.float32),
          "start": np.zeros((R, 1, 2), np.float32), "lift_prev": np.zeros((R, 1, 1), np.float32),
          "cursor": np.zeros((R, 1), np.float32)}
    pk = np.zeros((NL, R, heads, S_roll, hd), np.float32)
    pv = np.zeros_like(pk)
    g = torch.Generator().manual_seed(7)
    feat = torch.zeros(R // 2, 1, 7)
    feat[..., 6] = 1
    xy = torch.zeros(R // 2, 2)
    worst = 0.0
    for t in range(24):
        feat_run = torch.cat((feat, feat))
        with torch.no_grad():
            hidden = gen._decode_step(feat_run, cache, t).float()
            c, u = hidden.chunk(2)
            ref_geom = gen.mdn_head(c + 0.5 * (c - u))[:, 0]
        res = s_step.run(None, {"feat": feat_run.numpy(), "offset": np.array([t], np.int64), **st,
                                "past_k": pk, "past_v": pv, "cross_k": o[0], "cross_v": o[1], "anchors": o[2],
                                "text_end": o[3], "spatial": o[4], "pad_mask": o[5], "style_z": z.numpy(),
                                "cfg_scale": np.array([1.5], np.float32)})
        geom, nk, nv = res[0], res[1], res[2]
        st = {"low": res[3], "high": res[4], "start": res[5], "lift_prev": res[6], "cursor": res[7]}
        pk[:, :, :, t] = nk[:, :, :, 0]
        pv[:, :, :, t] = nv[:, :, :, 0]
        err = float(np.max(np.abs(ref_geom.numpy() - geom)))
        worst = max(worst, err / max(1.0, float(np.abs(ref_geom.numpy()).max())))
        # advance both with the same sampled action (pen down, small random move; lift every 9 steps)
        delta = torch.randn(B, 2, generator=g) * 0.15
        xy = xy + delta
        lift = 1.0 if t % 9 == 8 else 0.0
        feat = torch.cat((delta, xy.clamp(-36, 36), torch.full((B, 1), 1 - lift), torch.full((B, 1), lift),
                          torch.zeros(B, 1)), -1).unsqueeze(1)
    print(f"  {'ok ' if worst < 3e-3 else 'BAD'} step rollout (24 steps, CFG 1.5) worst rel diff {worst:.2e}")
    if worst >= 3e-3:
        raise SystemExit("step parity failure")

    # two different point counts: the graph must not have the export example's length baked in
    demo2 = demo + [np.cumsum(rng.normal(0, 0.1, (70, 2)), 0) + [3.0, 0.2]]
    n2, _, _, _ = T.normalize_strokes(demo2)
    f2, k2 = T.point_features(T.resample(n2)[0])
    for tag, (ff, kk) in (("", (f_np, k_np)), ("_len2", (f2, k2))):
        with torch.no_grad():
            mu, ls = tm(torch.from_numpy(ff)[None], torch.from_numpy(kk)[None],
                        torch.zeros(1, len(kk), dtype=torch.bool))
        o = s_time.run(None, {"feats": ff[None], "kinds": kk[None]})
        _check("timing_mu" + tag, mu, o[0], 2e-3)
        _check("timing_sig" + tag, ls, o[1], 2e-3)

    # ---------------------------------------------------------------- manifest
    neat = np.load(ARGS.neat_style).astype(np.float32).reshape(-1)
    manifest = {
        "format": "inkforge-ipad-v1",
        "model_name": "InkForge v3 (spelled) + learned pen timing",
        "source_checkpoint": Path(ARGS.generator).name,
        "quantization": "fp16-weights" if ARGS.fp16_weights else "fp32",
        "files": {k: {"file": p.name, "sha256": _sha(p), "bytes": p.stat().st_size}
                  for k, p in (("text", text_path), ("step", step_path), ("timing", timing_path))},
        "config": {"d_model": cfg.d_model, "n_heads": heads, "head_dim": hd, "dec_layers": NL,
                   "mdn_components": cfg.mdn_components, "style_dim": cfg.style_dim,
                   "coord_clip": cfg.coord_clip, "abs_x_clip": cfg.abs_x_clip, "abs_y_clip": cfg.abs_y_clip,
                   "sigma_min": cfg.sigma_min, "max_steps": int(gen.dec_rope.cos_cached.shape[0]),
                   "max_text_len": cfg.max_text_len},
        "sampling": {"temperature": 0.24, "cfg_scale": 1.5, "pen_temperature": 1.0, "jump_temp_scale": 0.55,
                     "min_p": 0.03, "candidates": 3},
        "tokenizer": {"tokens": list(tok.tokens), "spell_functions": tok.spell_functions,
                      "pad_id": tok.pad_id, "bos_id": tok.bos_id, "eos_id": tok.eos_id, "unk_id": tok.unk_id},
        "neat_style": [round(float(v), 6) for v in neat],
        "timing": {"spacing": T.SPACING, "max_points": T.MAX_POINTS, "n_features": T.N_FEATURES,
                   "draw_range_ms": list(T.DRAW_RANGE_MS), "lift_range_ms": list(T.LIFT_RANGE_MS),
                   "noise": 0.85, "writer_spread": 0.22},
    }
    (out / "inkforge_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for p in (text_path, step_path, timing_path):
        print(f"[export] {p.name}: {p.stat().st_size / 1e6:.1f} MB")
    print(f"[export] bundle ready: {out}")


if __name__ == "__main__":
    main()
