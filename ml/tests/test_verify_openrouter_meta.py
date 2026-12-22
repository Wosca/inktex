from __future__ import annotations

import io
import json
from pathlib import Path
from unittest import mock

import pytest

from inkforge import verify_openrouter as vo
from inkforge.audit_human_cache_meta import decode_strokes_from_cache, is_clean_human_sample
from inkforge.mine_vlm_dpo_pairs import select_best_dpo_pair
from inkforge.triage_human_meta import classify_triage
import numpy as np


def test_normalize_for_vlm_compare_brace_and_macro_aliases() -> None:
    assert vo._normalize_for_vlm_compare(r"ds_{d+1}^{2}=-{dx}^{2}+{ds}_{d}^{2}") == vo._normalize_for_vlm_compare(
        r"ds^2_{d+1} = -dx^2 + ds^2_d"
    )
    assert vo._normalize_for_vlm_compare(r"\varphi + \varepsilon \leqslant f^{\prime}(x) + \cdots") == vo._normalize_for_vlm_compare(
        r"\phi + \epsilon \leq f'(x) + \ldots"
    )
    assert vo._normalize_for_vlm_compare(r"\frac{1}{\sqrt{\pi}}") == vo._normalize_for_vlm_compare(r"\frac{1}{\sqrt{\pi}}")
    assert vo._normalize_for_vlm_compare(r"Q = (\begin{matrix}t \\ x\end{matrix})") == vo._normalize_for_vlm_compare(
        r"Q = \begin{pmatrix}t \\ x\end{pmatrix}"
    )


def test_triage_and_cache_and_dpo_helpers() -> None:
    assert classify_triage(r"\rightarrow", r"\shortrightarrow", r"\rightarrow")[0] == "quarantine_likely_mislabeled"
    assert classify_triage(r"f'(\bar{x})", r"f^{\prime}(\overline{x})", r"f''(\overline{x})")[0] == "confirmed_hard_clean"
    assert classify_triage(r"Ker(T)", r"ker(T)", r"Ker(T)")[0] == "case_or_alias_only"
    assert classify_triage(r"a", r"b", r"c")[0] == "ambiguous_illegible"

    xy = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float16)
    pen = np.array([0, 1, 0, 1], dtype=np.uint8)
    st = decode_strokes_from_cache(xy, pen)
    assert len(st) == 2 and st[0].shape == (2, 2) and st[1].shape == (2, 2)

    assert is_clean_human_sample({"exact": True, "legibility": 4, "overlap_or_clipping": False}) is True
    assert is_clean_human_sample({"exact": False, "legibility": 2, "overlap_or_clipping": False}) is False
    assert is_clean_human_sample({"exact": False, "legibility": 4, "overlap_or_clipping": True}) is False

    cands = [
        {"rollout_idx": 0, "vlm_audit": {"exact": True, "legibility": 5, "naturalness": 4, "overlap_or_clipping": False, "baseline_drift": False}},
        {"rollout_idx": 1, "vlm_audit": {"exact": False, "legibility": 2, "naturalness": 3, "overlap_or_clipping": True, "baseline_drift": True}},
    ]
    pair = select_best_dpo_pair(cands)
    assert pair is not None and pair[0]["rollout_idx"] == 0 and pair[1]["rollout_idx"] == 1


def test_parse_vlm_verdict_json_multi_objective_fields() -> None:
    raw = """```json
    {
      "1": {
        "latex": "\\frac{1}{\\sqrt{\\pi}}",
        "legible": false,
        "legibility": 3,
        "naturalness": 5,
        "overlap_or_clipping": false,
        "baseline_drift": true,
        "style": "messy-fast",
        "reason": "slightly messy pi"
      },
      "2": {
        "latex": "x^2 + 1",
        "legible": true,
        "legibility": 9,
        "naturalness": 0,
        "overlap_or_clipping": true,
        "baseline_drift": false,
        "style": "cramped",
        "reason": "crowded"
      }
    }
    ```"""
    parsed = vo.parse_vlm_verdict_json(raw, 2)
    assert parsed[1]["ok"] is False
    assert parsed[1]["legibility"] == 3
    assert parsed[1]["naturalness"] == 5
    assert parsed[1]["overlap_or_clipping"] is False
    assert parsed[1]["baseline_drift"] is True
    assert parsed[1]["style"] == "messy_fast"
    assert parsed[2]["ok"] is True
    assert parsed[2]["legibility"] == 5
    assert parsed[2]["naturalness"] == 1
    assert parsed[2]["overlap_or_clipping"] is True
    assert parsed[2]["style"] == "cramped"


def test_blind_exact_match_overrides_conservative_legible_false() -> None:
    fake_api_resp = {
        "model": "muse-ember-1.1",
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "1": {
                                "latex": r"\frac{1}{\sqrt{\pi}}",
                                "legible": False,
                                "legibility": 3,
                                "naturalness": 4,
                                "overlap_or_clipping": False,
                                "baseline_drift": False,
                                "style": "messy_fast",
                                "reason": "a bit messy",
                            },
                            "2": {
                                "latex": r"x^3 + 1",
                                "legible": True,
                                "legibility": 4,
                                "naturalness": 4,
                                "overlap_or_clipping": False,
                                "baseline_drift": False,
                                "style": "normal",
                                "reason": "clear",
                            },
                        }
                    )
                }
            }
        ],
    }

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(fake_api_resp).encode("utf-8")

    with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
        verdicts, used_model = vo.call_openrouter_audit_grid(
            b"\x89PNG\r\n\x1a\n",
            [r"\frac{1}{\sqrt{\pi}}", r"x^2 + 1"],
            api_key="test-key",
            models=["muse-ember-1.1"],
            provider="meta",
            mode="blind",
            reasoning_effort="minimal",
        )

    assert used_model == "muse-ember-1.1"
    assert verdicts[1]["ok"] is True
    assert verdicts[1]["exact"] is True
    assert verdicts[1]["vlm_legible"] is False
    assert verdicts[1]["legibility"] == 3
    assert verdicts[1]["naturalness"] == 4
    assert verdicts[1]["style"] == "messy_fast"
    assert verdicts[2]["ok"] is False
    assert verdicts[2]["exact"] is False


def test_audit_shard_multi_worker_and_resume(tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    out_ok = tmp_path / "ok.jsonl"
    out_rej = tmp_path / "rej.jsonl"

    rows = []
    for i in range(9):
        rows.append(
            {
                "id": f"rec_{i}",
                "latex": f"x_{i} + 1",
                "strokes": [{"points": [{"x": 0.0, "y": 0.0}, {"x": 10.0, "y": 10.0}]}],
            }
        )
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def _fake_grid(png_bytes: bytes, targets: list[str], api_key: str, **kwargs: object) -> tuple[dict[int, dict[str, object]], str]:
        verdicts: dict[int, dict[str, object]] = {}
        for idx, tex in enumerate(targets, start=1):
            # Reject rec_1 and rec_4 on grid, rescue rec_4 on single recheck
            is_single = len(targets) == 1
            bad_grid = tex in ("x_1 + 1", "x_4 + 1") and not is_single
            still_bad = tex == "x_1 + 1"
            ok = (not bad_grid) and (not still_bad)
            verdicts[idx] = {
                "ok": ok,
                "exact": ok,
                "vlm_legible": ok,
                "latex": tex if ok else "wrong",
                "legibility": 5 if ok else 2,
                "naturalness": 4,
                "overlap_or_clipping": not ok,
                "baseline_drift": False,
                "style": "normal",
                "reason": "blind_exact_match" if ok else "blind_mismatch",
            }
        return verdicts, "muse-ember-1.1"

    with mock.patch.object(vo, "call_openrouter_audit_grid", side_effect=_fake_grid):
        stats = vo.audit_shard(
            inp,
            out_ok,
            out_rej,
            api_key="test-key",
            models=["muse-ember-1.1"],
            provider="meta",
            tiles_per_call=3,
            recheck_failed=True,
            min_delay_s=0.0,
            rpm=6000.0,
            workers=3,
        )

    assert stats["accepted"] == 8
    assert stats["rejected"] == 1
    ok_rows = [json.loads(line) for line in out_ok.read_text(encoding="utf-8").splitlines()]
    rej_rows = [json.loads(line) for line in out_rej.read_text(encoding="utf-8").splitlines()]
    assert len(ok_rows) == 8
    assert len(rej_rows) == 1
    assert rej_rows[0]["id"] == "rec_1"
    rec4 = next(r for r in ok_rows if r["id"] == "rec_4")
    assert rec4["metadata"]["vlm_audit"]["ok"] is True
    assert rec4["metadata"]["vlm_audit"]["recheck"]["ok"] is True
    assert rec4["metadata"]["vlm_audit"]["legibility"] == 5

    # Second call should skip all 9 already-done records
    with mock.patch.object(vo, "call_openrouter_audit_grid", side_effect=AssertionError("should not be called")):
        stats2 = vo.audit_shard(
            inp,
            out_ok,
            out_rej,
            api_key="test-key",
            models=["muse-ember-1.1"],
            provider="meta",
            tiles_per_call=3,
            workers=3,
        )
    assert stats2 == {"accepted": 0, "rejected": 0, "calls": 0}
