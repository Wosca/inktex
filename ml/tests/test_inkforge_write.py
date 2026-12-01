"""CPU coverage for the `inkforge.write` formula planner."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkforge.tokenizer import InkForgeTokenizer  # noqa: E402
from inkforge.write import plan_prompt  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer() -> InkForgeTokenizer:
    return InkForgeTokenizer.build(
        [r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a} \sqrt[3]{y} \frac{1}{z} \binom{n}{k} ! ( )"], min_frequency=1
    )


def _ops(node: dict) -> set[str]:
    found = {node["op"]}
    for key in ("num", "den", "body", "index", "top", "bot"):
        if isinstance(node.get(key), dict):
            found |= _ops(node[key])
    for child in node.get("items", []):
        found |= _ops(child)
    return found


def test_quadratic_formula_becomes_fraction_with_nested_root(tokenizer):
    prompt = plan_prompt(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", tokenizer)

    assert prompt.kind == "tree"
    assert {"frac", "sqrt", "cell"} <= _ops(prompt.meta["tree"])
    assert "b^2 - 4ac" in prompt.cells
    assert all(r"\frac" not in cell and r"\sqrt" not in cell for cell in prompt.cells)


def test_nth_root_index_is_a_cell_and_small_fraction_stays_native(tokenizer):
    prompt = plan_prompt(r"\sqrt[3]{\frac{x+1}{x-1}}", tokenizer)

    root = prompt.meta["tree"]
    assert root["op"] == "sqrt"
    assert prompt.cells[root["index"]["i"]] == "3"
    # Short, un-nested fractions are written by the model itself, not composed.
    assert root["body"]["op"] == "cell"
    assert prompt.cells[root["body"]["i"]] == r"\frac{x+1}{x-1}"


def test_nested_fraction_is_composed(tokenizer):
    prompt = plan_prompt(r"\frac{1}{1 + \frac{1}{x}}", tokenizer)

    tree = prompt.meta["tree"]
    assert tree["op"] == "frac"
    assert prompt.cells[tree["num"]["i"]] == "1"


def test_short_formula_stays_one_cell(tokenizer):
    prompt = plan_prompt("x+1", tokenizer)

    assert prompt.kind == "single"
    assert prompt.cells == ["x+1"]


def test_unknown_token_is_rejected(tokenizer):
    with pytest.raises(ValueError):
        plan_prompt(r"\heartsuit", tokenizer)
