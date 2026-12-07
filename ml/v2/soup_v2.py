"""Uniform weight soup of matched InkTeX v2 checkpoints (offline, CPU only).

Built for the Stage C matched pair (``arm_human`` vs ``arm_synth20``): average the **EMA** weights
(``model_state_dict``) of the two end-of-run ``recovery.pt`` files 50/50 and write an eval-only
checkpoint that ``v2.eval_v2`` loads unchanged.

Strictness (every check fails loudly, nothing is silently repaired):
  - Same checkpoint ``format``, ``stage``, ``global_step`` (``--expect-step`` pins it), ``model_config``
    and ``tokenizer`` payloads, and no LoRA.
  - EMA provenance: a source must carry ``ema_updates`` (``recovery.pt`` written by ``train_v2``). A
    ``best.pt`` has no such marker; it is refused unless ``--allow-unverified-ema``.
  - Identical state-dict key sets, shapes and dtypes. Floating tensors are averaged in float64 and cast
    back; every non-floating tensor (integer/bool buffers) must be bit-identical across sources.
  - The souped weights load into a fresh ``InkTeXV2Model`` with ``strict=True`` (``--no-verify-model``
    skips this, e.g. in unit tests without the model class).

Inputs are never modified: they are opened read-only, the output path may not resolve to any input,
an existing output is refused unless ``--overwrite``, the write goes through a temp file, and source
SHA-256 digests are taken before and re-checked after the write. The output carries no optimizer,
scaler or live weights, only ``model_state_dict`` plus a ``soup`` provenance block.

Usage:
  python -m v2.soup_v2 --checkpoint human=E:\\...\\arm_human\\recovery.pt \\
      --checkpoint synth20=E:\\...\\arm_synth20\\recovery.pt --expect-step 1000 \\
      --output E:\\...\\soup_human_synth20\\soup.pt
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

CHECKPOINT_FORMAT_V2 = "inktex-v2-checkpoint-v1"   # must equal v2.train_v2.CHECKPOINT_FORMAT_V2 (tested)
SOUP_FORMAT = "inktex-v2-soup-v1"
STATE_KEY = "model_state_dict"


class SoupError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:   # legacy (non-zipfile) serialization cannot be mmapped
        return torch.load(path, map_location="cpu", weights_only=False)


def _first_diff(a: Any, b: Any, prefix: str = "") -> str:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{prefix}{k}: present in only one"
            d = _first_diff(a[k], b[k], f"{prefix}{k}.")
            if d:
                return d
        return ""
    if a == b:
        return ""
    return f"{prefix.rstrip('.')}: {a!r} != {b!r}" if prefix else f"{a!r} != {b!r}"


def check_compatible(
    payloads: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    *,
    expect_step: int | None = None,
    allow_unverified_ema: bool = False,
) -> None:
    ref = payloads[0]
    for name, p in zip(names, payloads):
        if p.get("format") != CHECKPOINT_FORMAT_V2:
            raise SoupError(f"{name}: format {p.get('format')!r} != {CHECKPOINT_FORMAT_V2!r}")
        if p.get("soup") is not None:
            raise SoupError(f"{name}: is already a soup; soup the original checkpoints instead")
        if p.get("lora_enabled"):
            raise SoupError(f"{name}: LoRA checkpoints are not souped")
        if STATE_KEY not in p:
            raise SoupError(f"{name}: missing {STATE_KEY}")
        if "ema_updates" not in p and not allow_unverified_ema:
            raise SoupError(
                f"{name}: no ema_updates marker, so {STATE_KEY} is not provably EMA (best.pt never records it); "
                "use the end-of-run recovery.pt or pass --allow-unverified-ema"
            )
        if expect_step is not None and p.get("global_step") != expect_step:
            raise SoupError(f"{name}: global_step {p.get('global_step')} != expected {expect_step}")
        for field in ("stage", "global_step", "model_config", "tokenizer"):
            if field not in p:
                raise SoupError(f"{name}: missing {field}")
            d = _first_diff(ref[field], p[field])
            if d:
                raise SoupError(f"{names[0]} vs {name}: {field} differs ({d})")

    ref_sd = ref[STATE_KEY]
    for name, p in zip(names[1:], payloads[1:]):
        sd = p[STATE_KEY]
        only_ref = sorted(set(ref_sd) - set(sd))
        only_other = sorted(set(sd) - set(ref_sd))
        if only_ref or only_other:
            raise SoupError(f"{names[0]} vs {name}: state keys differ (only first: {only_ref[:5]}, only second: {only_other[:5]})")
        for k, t in ref_sd.items():
            o = sd[k]
            if tuple(t.shape) != tuple(o.shape) or t.dtype != o.dtype:
                raise SoupError(f"{k}: {tuple(t.shape)}/{t.dtype} vs {tuple(o.shape)}/{o.dtype} in {name}")
            if not t.is_floating_point() and not torch.equal(t, o):
                raise SoupError(f"{k}: non-floating tensor differs between {names[0]} and {name}")


def average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]], weights: Sequence[float]
) -> dict[str, torch.Tensor]:
    if len(state_dicts) != len(weights) or not state_dicts:
        raise SoupError("need one weight per state dict")
    total = float(sum(weights))
    if any(w < 0 for w in weights) or abs(total - 1.0) > 1e-9:
        raise SoupError(f"weights must be non-negative and sum to 1, got {list(weights)}")
    out: dict[str, torch.Tensor] = {}
    for k, t in state_dicts[0].items():
        if not t.is_floating_point():
            out[k] = t.detach().clone()
            continue
        acc = torch.zeros(t.shape, dtype=torch.float64)
        for sd, w in zip(state_dicts, weights):
            acc.add_(sd[k].detach().to(torch.float64), alpha=float(w))
        out[k] = acc.to(t.dtype).contiguous()
    return out


def build_soup_payload(
    payloads: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    paths: Sequence[Path],
    digests: Sequence[str],
    weights: Sequence[float],
) -> dict[str, Any]:
    ref = payloads[0]
    return {
        "format": CHECKPOINT_FORMAT_V2,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "stage": ref["stage"],
        "global_step": ref["global_step"],
        "epoch": None,
        "model_config": ref["model_config"],
        "tokenizer": ref["tokenizer"],
        STATE_KEY: average_state_dicts([p[STATE_KEY] for p in payloads], weights),
        "lora_enabled": False,
        "metrics": {},
        "soup": {
            "format": SOUP_FORMAT,
            "method": "uniform" if len(set(weights)) == 1 else "weighted",
            "state_key": STATE_KEY,
            "weights": [float(w) for w in weights],
            "sources": [
                {
                    "name": n, "path": str(pth), "sha256": dg, "stage": p.get("stage"),
                    "global_step": p.get("global_step"), "ema_updates": p.get("ema_updates"),
                    "saved_at": p.get("saved_at"),
                }
                for n, pth, dg, p in zip(names, paths, digests, payloads)
            ],
        },
    }


def verify_loads(payload: Mapping[str, Any]) -> None:
    from .model import InkTeXV2Config, InkTeXV2Model

    cfg = InkTeXV2Config.from_dict({**payload["model_config"], "vision_pretrained": False})
    model = InkTeXV2Model(cfg)
    model.load_state_dict(payload[STATE_KEY], strict=True)


def soup_checkpoints(
    named_paths: Sequence[tuple[str, Path]],
    output: Path,
    *,
    weights: Sequence[float] | None = None,
    expect_step: int | None = None,
    allow_unverified_ema: bool = False,
    overwrite: bool = False,
    verify_model: bool = True,
) -> dict[str, Any]:
    if len(named_paths) < 2:
        raise SoupError("a soup needs at least two checkpoints")
    names = [n for n, _ in named_paths]
    if len(set(names)) != len(names):
        raise SoupError(f"duplicate names: {names}")
    paths = [Path(p).resolve() for _, p in named_paths]
    if len(set(paths)) != len(paths):
        raise SoupError("the same checkpoint file was given twice")
    out = Path(output).resolve()
    tmp = out.with_name(out.name + ".tmp")
    if out in paths or tmp in paths:
        raise SoupError(f"output {out} would overwrite an input")
    if out.exists() and not overwrite:
        raise SoupError(f"{out} exists; pass --overwrite to replace it")
    w = list(weights) if weights is not None else [1.0 / len(paths)] * len(paths)

    digests_before = [sha256_file(p) for p in paths]
    payloads = [_load(p) for p in paths]
    check_compatible(payloads, names, expect_step=expect_step, allow_unverified_ema=allow_unverified_ema)
    soup = build_soup_payload(payloads, names, paths, digests_before, w)
    if verify_model:
        verify_loads(soup)
    del payloads

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup, tmp)
    tmp.replace(out)

    digests_after = [sha256_file(p) for p in paths]
    if digests_after != digests_before:
        raise SoupError("an input checkpoint changed while souping; discard the output")
    report = {k: v for k, v in soup.items() if k != STATE_KEY}
    report["output"] = str(out)
    report["output_sha256"] = sha256_file(out)
    report["n_tensors"] = len(soup[STATE_KEY])
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _parse_named(values: Sequence[str]) -> list[tuple[str, Path]]:
    out = []
    for v in values:
        if "=" not in v:
            raise SystemExit(f"--checkpoint expects name=path, got {v!r}")
        name, path = v.split("=", 1)
        out.append((name.strip(), Path(path.strip())))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Uniform EMA weight soup of matched InkTeX v2 checkpoints")
    ap.add_argument("--checkpoint", action="append", required=True, help="name=path (repeat, >=2)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--weights", type=float, nargs="+", default=None, help="default: uniform")
    ap.add_argument("--expect-step", type=int, default=None, help="require every source at this global_step")
    ap.add_argument("--allow-unverified-ema", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-verify-model", action="store_true")
    args = ap.parse_args(argv)
    report = soup_checkpoints(
        _parse_named(args.checkpoint), args.output, weights=args.weights, expect_step=args.expect_step,
        allow_unverified_ema=args.allow_unverified_ema, overwrite=args.overwrite,
        verify_model=not args.no_verify_model,
    )
    print(json.dumps({k: report[k] for k in ("output", "output_sha256", "global_step", "soup")}, indent=2, default=str))


if __name__ == "__main__":
    main()
