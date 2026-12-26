"""Writes the tiny ONNX models in ../Fixtures. Needs `pip install onnx`."""

from pathlib import Path

import onnx
from onnx import TensorProto as T, helper as h

OUT = Path(__file__).resolve().parent.parent / "Fixtures"


def save(name, nodes, inputs, outputs, initializers=()):
    graph = h.make_graph(nodes, name, inputs, outputs, list(initializers))
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / f"{name}.onnx")


def tensor(name, dtype, shape):
    return h.make_tensor_value_info(name, dtype, shape)


# BOOL input and output: y = mask ? x : 0
save(
    "bool_mask",
    [h.make_node("Where", ["mask", "x", "zero"], ["y"]), h.make_node("Not", ["mask"], ["inverted"])],
    [tensor("x", T.FLOAT, ["batch", "len"]), tensor("mask", T.BOOL, ["batch", "len"])],
    [tensor("y", T.FLOAT, ["batch", "len"]), tensor("inverted", T.BOOL, ["batch", "len"])],
    [h.make_tensor("zero", T.FLOAT, [], [0.0])],
)

# FLOAT16 cache that grows along axis 2 and starts at length 0, like the decoder's past_k / past_v
save(
    "fp16_cache",
    [
        h.make_node("Cast", ["step"], ["step16"], to=T.FLOAT16),
        h.make_node("Concat", ["past", "step16"], ["present"], axis=2),
        h.make_node("Cast", ["present"], ["present32"], to=T.FLOAT),
        h.make_node("ReduceSum", ["present32"], ["total"], keepdims=0),
    ],
    [tensor("past", T.FLOAT16, ["batch", 2, "past_len", 4]), tensor("step", T.FLOAT, ["batch", 2, "new_len", 4])],
    [tensor("present", T.FLOAT16, ["batch", 2, "past_len + new_len", 4]), tensor("total", T.FLOAT, [])],
)

# Runs for as long as `iterations` says: x = cos(x), repeated
body = h.make_graph(
    [h.make_node("Identity", ["cond_in"], ["cond_out"]), h.make_node("Cos", ["x_in"], ["x_out"])],
    "body",
    [tensor("i", T.INT64, []), tensor("cond_in", T.BOOL, []), tensor("x_in", T.FLOAT, ["n"])],
    [tensor("cond_out", T.BOOL, []), tensor("x_out", T.FLOAT, ["n"])],
)
save(
    "long_loop",
    [h.make_node("Loop", ["iterations", "", "x"], ["y"], body=body)],
    [tensor("iterations", T.INT64, []), tensor("x", T.FLOAT, ["n"])],
    [tensor("y", T.FLOAT, ["n"])],
)

# FLOAT16 weights, big enough to be stored outside the graph file: y = x @ weights + offset
SIZE = 64
save(
    "fp16_weights",
    [
        h.make_node("Cast", ["x"], ["x16"], to=T.FLOAT16),
        h.make_node("MatMul", ["x16", "weights"], ["product"]),
        h.make_node("Add", ["product", "offset"], ["sum"]),
        h.make_node("Cast", ["sum"], ["y"], to=T.FLOAT),
    ],
    [tensor("x", T.FLOAT, ["batch", SIZE])],
    [tensor("y", T.FLOAT, ["batch", SIZE])],
    [
        h.make_tensor("weights", T.FLOAT16, [SIZE, SIZE], [(i * 7 % 13 - 6) / 8 for i in range(SIZE * SIZE)]),
        h.make_tensor("offset", T.FLOAT16, [SIZE], [i / 4 for i in range(SIZE)]),
    ],
)
