"""Split ONNX export for any `inktex-v3-checkpoint-v1` model (v3 Tiny, v4 Base, or a smaller student).

  encoder.onnx       images + ink chunks -> memory, memory_mask and the per-layer cross-attention keys/values (computed once per expression)
  decoder_step.onnx  token ids + position + self-attention cache + those keys/values -> logits + grown self-attention cache
  lm.onnx            (`--lm-checkpoint`) LatexPriorV4 log-probabilities of whole `[BOS, *body, EOS, PAD...]` sequences

Every size comes from the checkpoint's own config. One graph pair covers everything the PyTorch decoder does:
  modalities  vision only: `chunk_mask` all True. Ink only: `image_widths` 0. Same result as leaving that input out in PyTorch.
  beams       the decoder batch N may be a multiple K of the encoder batch B, with the K beams of a row contiguous. Cross K/V stay at B.
  R2L         start from `bos_r2l_id`. `token_ids` may hold several tokens, so a whole hypothesis can be scored in one call.

`--fp16` and `--int8` write extra `<graph>_fp16.onnx` / `<graph>_int8.onnx` files next to the FP32 ones. The FP16 decoder caches are FP16
too; images, ink features and logits stay FP32. onnxruntime's x64 CPU provider runs most FP16 operators in FP32, so its parity check
proves the graph and the rounded weights, not a native FP16 device. `fp16_problems` covers the rest: it refuses constants that a GPU or
Neural Engine cannot hold, and `--verify` records how close every FP16 tensor comes to the limit.

  python -m v3.export_onnx_v3 --checkpoint soup.pt --output bundle --fp16 --verify --verify-shards <v4-shards>

Inference needs only this class, onnxruntime and `manifest.json`:
  rec = OnnxRecognizerV3("bundle", precision="fp16"); rec.latex(rec.greedy(featurize_eval_rows([...], use_vision=True, use_strokes=True)))
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v2.ink_preprocess import CHUNK_BUCKETS, InkPreprocessV2Config  # noqa: E402
from v3.model_v3 import InkTeXV3Config, InkTeXV3Model, load_v3_checkpoint  # noqa: E402
from v3.vision_raster_v3 import PADDING_V3, TARGET_GLYPH_PX_V3, WIDTH_BUCKETS_V3, WIDTH_MULTIPLE_V3  # noqa: E402

MANIFEST_FORMAT_V3 = "inktex-onnx-v3"
OPSET = 18
ENCODER_INPUTS = ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask", "writer_style")
LM_OUTPUTS = ("sum_lp", "mean_lp", "min_lp")
FP32_ATOL = 1e-3  # largest allowed difference of the FP32 logits and LM scores
FP16_LM_ATOL = 0.25  # the LM sums log-probabilities over a whole expression, and its fitted reranking weights are about 0.1


FP16_MAX, FP16_TINY = 65504.0, 2.0**-14  # the smallest normal number: Apple's Neural Engine reads anything below as 0
FP16_HEADROOM = 4.0  # every FP16 tensor must stay this far below FP16_MAX
MASKED = -1e4  # attention bias of a hidden position. exp(MASKED) is 0 in FP32 and FP16, and adding scores to it cannot overflow


# --------------------------------------------------------------------------- Graphs


class ExportAttention(TorchFunctionMode):
    """Writes out `scaled_dot_product_attention` with finite masks and, with `by_head`, one head after the other.

    PyTorch hides positions with -inf, which the exporter copies (or turns into -65504, one negative score away from -inf). That is legal
    in FP16, but softmax backends disagree on it. And the scores of all heads at once are the largest tensors of the encoder: 8 x 2304 x 2304
    for a 1536 px strip, several copies of which live at the same time."""

    def __init__(self, by_head: bool = False) -> None:
        super().__init__()
        self.by_head = by_head

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            return self.attend(*args, **(kwargs or {}))
        if func is torch.Tensor.masked_fill and len(args) == 3 and args[2] == -float("inf"):
            args = (*args[:2], MASKED)
        return func(*args, **(kwargs or {}))

    def attend(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        if dropout_p:
            raise ValueError("Export the model in eval mode")
        if is_causal:
            at = torch.arange(q.shape[2])
            attn_mask = torch.zeros((), dtype=q.dtype).masked_fill(at[None] > at[:, None], MASKED)[None, None]
        elif attn_mask is not None:
            attn_mask = attn_mask.to(q.dtype)
        q = q * q.shape[-1] ** -0.5

        def head(q, k, v, bias):
            scores = q @ k.transpose(-1, -2)
            return (scores if bias is None else scores + bias).softmax(-1) @ v

        if not self.by_head:
            return head(q, k, v, attn_mask)
        one = lambda x, i: x if x is None or x.shape[1] == 1 else x[:, i : i + 1]  # noqa: E731
        return torch.cat([head(*(one(x, i) for x in (q, k, v, attn_mask))) for i in range(q.shape[1])], 1)


class EncoderExport(nn.Module):
    def __init__(self, model: InkTeXV3Model):
        super().__init__()
        self.model = model

    def forward(self, images, image_widths, chunk_points, chunk_point_mask, chunk_meta, chunk_mask, writer_style):
        with ExportAttention(by_head=True):
            memory, mask, _ = self.model.encode(
                images=images, image_widths=image_widths, chunk_points=chunk_points, chunk_point_mask=chunk_point_mask,
                chunk_meta=chunk_meta, chunk_mask=chunk_mask, writer_style=writer_style, modality_mode="bimodal",
            )
        kv = [layer.project_memory(memory) for layer in self.model.decoder.layers]
        return (memory, mask, *(k for k, _ in kv), *(v for _, v in kv))


class DecoderStepExport(nn.Module):
    """`SharedBidiDecoderV3._step`, generalised to S >= 1 new tokens (same ALiBi bias, plus the causal mask inside the block)."""

    def __init__(self, model: InkTeXV3Model):
        super().__init__()
        self.decoder = model.decoder

    def forward(self, token_ids, position, past_k, past_v, cross_k, cross_v, memory_mask):
        dec = self.decoder
        x = dec.token_embedding(token_ids)
        n, s, d = x.shape
        b = memory_mask.shape[0]
        total = past_k[0].shape[2] + s
        dist = (position + torch.arange(s))[:, None] - torch.arange(total)[None, :]
        self_bias = -dec.alibi_slopes[None, :, None, None] * dist.clamp_min(0).float()[None, None]
        self_bias = self_bias.masked_fill((dist < 0)[None, None], MASKED)
        mem_bias = torch.zeros(memory_mask.shape, dtype=x.dtype).masked_fill(memory_mask, MASKED)[:, None, None, :]
        new_k, new_v = [], []
        for layer, pk, pv, ck, cv in zip(dec.layers, past_k, past_v, cross_k, cross_v):
            heads, dh = layer.num_heads, layer.head_dim
            q, k, v = layer.self_qkv(layer.norm1(x)).reshape(n, s, 3, heads, dh).permute(2, 0, 3, 1, 4).unbind(0)
            k, v = torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2)
            x = x + layer.self_out(F.scaled_dot_product_attention(q, k, v, attn_mask=self_bias).transpose(1, 2).reshape(n, s, d))
            # Beams (and new tokens) are the queries of one attention call per memory row, so the cross K/V are never copied per beam
            cq = layer.cross_q(layer.norm2(x)).reshape(b, -1, heads, dh).transpose(1, 2)
            x = x + layer.cross_out(F.scaled_dot_product_attention(cq, ck, cv, attn_mask=mem_bias).transpose(1, 2).reshape(n, s, d))
            x = x + layer.ffn(layer.norm3(x))
            new_k.append(k)
            new_v.append(v)
        return (dec.output(dec.norm(x)), *new_k, *new_v)


class LatexPriorExport(nn.Module):
    def __init__(self, lm: nn.Module):
        super().__init__()
        self.lm = lm
        lm._get_rope(lm.cfg.max_seq_len, torch.device("cpu"))  # the tables become constants

    def forward(self, seq_ids):
        with ExportAttention():
            out = self.lm.encode_and_score_sequences(seq_ids)
        return tuple(out[k] for k in LM_OUTPUTS)


def _names(prefix: str, layers: int) -> list[str]:
    return [f"{prefix}_{i}" for i in range(layers)]


def _export(module: nn.Module, args: tuple, path: Path, inputs: Sequence[str], outputs: Sequence[str], dynamic: tuple) -> None:
    with torch.inference_mode(False), torch.no_grad():
        torch.onnx.export(module.eval(), args, path, input_names=list(inputs), output_names=list(outputs), dynamic_shapes=dynamic,
                          opset_version=OPSET, dynamo=True, external_data=False, verbose=False)
    _drop_metadata(path)


def _drop_metadata(path: Path) -> None:
    """The exporter notes a stack trace on every node, with the local paths of whoever ran it."""
    import onnx

    proto = onnx.load(str(path))
    for part in (proto, proto.graph, *proto.functions, *(n for f in proto.functions for n in f.node), *proto.graph.node, *proto.graph.initializer,
                 *proto.graph.input, *proto.graph.output, *proto.graph.value_info):
        del part.metadata_props[:]
    onnx.save(proto, str(path))


def export_encoder(model: InkTeXV3Model, path: Path) -> None:
    cfg, b, n, w = model.config, 2, 24, 256
    args = (
        torch.rand(b, cfg.vision_in_chans, cfg.vision_height, w), torch.tensor([w, w // 2]),
        torch.randn(b, n, cfg.chunk_size, cfg.point_dim), torch.zeros(b, n, cfg.chunk_size, dtype=torch.bool),
        torch.randn(b, n, cfg.chunk_meta_dim), torch.arange(n).expand(b, n) >= n - 4, torch.zeros(b, cfg.style_dim),
    )
    dyn = torch.export.Dim.DYNAMIC
    shapes = ({0: dyn, 3: dyn}, {0: dyn}, *({0: dyn, 1: dyn} for _ in range(4)), {0: dyn})
    kv = _names("cross_k", cfg.decoder_layers) + _names("cross_v", cfg.decoder_layers)
    _export(EncoderExport(model), args, path, ENCODER_INPUTS, ["memory", "memory_mask", *kv], shapes)


def export_decoder(model: InkTeXV3Model, path: Path) -> None:
    cfg = model.config
    layers, heads, dh = cfg.decoder_layers, cfg.decoder_heads, cfg.d_model // cfg.decoder_heads
    b, beams, past, mem, step = 2, 3, 5, 11, 2
    self_kv = lambda: [torch.randn(b * beams, heads, past, dh) for _ in range(layers)]  # noqa: E731
    cross_kv = lambda: [torch.randn(b, heads, mem, dh) for _ in range(layers)]  # noqa: E731
    args = (torch.randint(5, cfg.vocab_size, (b * beams, step)), torch.tensor([past]), self_kv(), self_kv(), cross_kv(), cross_kv(),
            torch.arange(mem).expand(b, mem) >= mem - 2)
    dyn = torch.export.Dim.DYNAMIC
    per_layer = [{0: dyn, 2: dyn}] * layers
    shapes = ({0: dyn, 1: dyn}, {}, per_layer, per_layer, per_layer, per_layer, {0: dyn, 1: dyn})
    kv = [_names(p, layers) for p in ("past_k", "past_v", "cross_k", "cross_v")]
    _export(DecoderStepExport(model), args, path, ["token_ids", "position", *sum(kv, []), "memory_mask"],
            ["logits", *_names("new_k", layers), *_names("new_v", layers)], shapes)


def export_lm(lm: nn.Module, path: Path) -> None:
    ids = torch.randint(5, lm.cfg.vocab_size, (3, 12))
    ids[0, 9:] = lm.cfg.pad_id
    dyn = torch.export.Dim.DYNAMIC
    _export(LatexPriorExport(lm), (ids,), path, ["seq_ids"], LM_OUTPUTS, ({0: dyn, 1: dyn},))


# --------------------------------------------------------------------------- Precision


# Kept in FP32: reductions and norms can overflow FP16. `Cast` keeps int -> float conversions exact and simplifies `_drop_round_trips`
_FP32_OPS = ("Cast", "LayerNormalization", "Softmax", "LogSoftmax", "Pow", "Sqrt", "Reciprocal", "Exp", "Log", "ReduceL2", "ReduceMean", "ReduceSum")


def _precise_nodes(graph: Any) -> list[str]:
    """Everything feeding a Sin/Cos (position x frequency reaches 767 rad, where FP16 steps are 0.5 rad) and everything computed from
    log-probabilities (a sequence sums to hundreds, where FP16 steps are 0.25)."""
    keep: set[str] = set()

    def spread(starts: Sequence[Any], neighbours: dict[str, list[Any]], side: str) -> None:
        todo = list(starts)
        while todo:
            node = todo.pop()
            if node.name not in keep:
                keep.add(node.name)
                todo += [n for name in getattr(node, side) for n in neighbours.get(name, [])]

    producers, users = {}, {}
    for node in graph.node:
        for name in node.output:
            producers.setdefault(name, []).append(node)
        for name in node.input:
            users.setdefault(name, []).append(node)
    spread([n for n in graph.node if n.op_type in ("Sin", "Cos")], producers, "input")
    spread([n for n in graph.node if n.op_type == "LogSoftmax"], users, "output")
    return sorted(keep)


def _constants(graph: Any) -> dict[str, np.ndarray]:
    from onnx import numpy_helper

    out = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            out |= {node.output[0]: numpy_helper.to_array(a.t) for a in node.attribute if a.name == "value"}
    return out


def _tiny(x: np.ndarray) -> bool:
    """A lone constant such as the 1e-6 that keeps a division finite. Weights may be tiny: losing those costs nothing."""
    return x.dtype.kind == "f" and x.size == 1 and 0 < abs(float(x.reshape(-1)[0])) < FP16_TINY


def fp16_problems(path: Path) -> list[str]:
    """What FP16 hardware cannot hold among the constants of an FP16 graph: values that are not finite, masks so low that adding a score
    overflows, and epsilons that become 0. onnxruntime's CPU provider would not notice any of them."""
    import onnx

    out = []
    for name, x in _constants(onnx.load(str(path)).graph).items():
        if x.dtype.kind != "f" or not x.size:
            continue
        if not np.isfinite(x).all():
            out.append(f"{name}: not finite")
        elif x.dtype == np.float16 and np.abs(x).max() > FP16_MAX / FP16_HEADROOM:
            out.append(f"{name}: {np.abs(x).max():.0f} is too close to {FP16_MAX:.0f}")
        elif x.dtype == np.float16 and _tiny(x):
            out.append(f"{name}: {float(x.reshape(-1)[0]):.1e} is below the smallest normal FP16 number")
    return out


def fp16_peak(path: Path, feeds: Sequence[dict[str, np.ndarray]]) -> dict[str, Any]:
    """The largest magnitude any FP16 tensor of an FP16 graph reaches over `feeds`, and which one. Infinite if one overflows."""
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(path))
    del proto.graph.value_info[:]  # still the types from before the conversion
    proto = onnx.shape_inference.infer_shapes(proto)
    have = {v.name: v.type.tensor_type.elem_type for v in (*proto.graph.value_info, *proto.graph.output)}
    made = {o: n.op_type for n in proto.graph.node for o in n.output if have.get(o) == onnx.TensorProto.FLOAT16}
    outputs = {o.name for o in proto.graph.output}
    proto.graph.output.extend(onnx.helper.make_empty_tensor_value_info(n) for n in made if n not in outputs)
    session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    top = {"value": 0.0, "tensor": ""}
    for feed in feeds:
        for name, x in zip(made, session.run(list(made), feed)):
            value = float(np.abs(x).max()) if x.size else 0.0
            if not value <= top["value"]:  # also true for NaN
                top = {"value": value if np.isfinite(value) else float("inf"), "tensor": f"{made[name]} {name}"}
    return top


def convert_fp16(src: Path, dst: Path, *, float_io: Sequence[str] = (*ENCODER_INPUTS, "logits", *LM_OUTPUTS),
                 precise: Callable[[Any], list[str]] = _precise_nodes) -> None:
    """`float_io` names the inputs and outputs that stay FP32, `precise(graph)` the nodes that do (on top of `_FP32_OPS`)."""
    import onnx
    from onnxruntime.transformers import float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    model = onnx.load(str(src))
    for i, node in enumerate(model.graph.node):
        node.name = f"n{i}_{node.op_type}"  # the block list works by name
    io = [v.name for v in (*model.graph.input, *model.graph.output)]
    keep = [n for n in io if n in float_io]
    tiny = {name for name, x in _constants(model.graph).items() if _tiny(x)}
    blocked = {*precise(model.graph), *(n.name for n in model.graph.node if tiny.intersection(n.input))}
    model = float16.convert_float_to_float16(
        model, keep_io_types=keep, op_block_list=[*float16.DEFAULT_OP_BLOCK_LIST, *_FP32_OPS], node_block_list=sorted(blocked),
    )
    _drop_round_trips(model.graph)
    wrapped = OnnxModel(model)
    wrapped.topological_sort()
    onnx.save(wrapped.model, str(dst))
    if problems := fp16_problems(dst):
        raise ValueError(f"{dst.name} is not safe on FP16 hardware: {'; '.join(problems)}")


def _drop_round_trips(graph: Any) -> None:
    """The converter rounds every tensor to FP16 and back even between two FP32 nodes, which defeats the block lists. Read the original."""
    from onnx import TensorProto

    casts = {n.output[0]: (n.input[0], n.attribute[0].i) for n in graph.node if n.op_type == "Cast"}

    def original(name: str) -> str:
        half, to = casts.get(name, ("", 0))
        full, to_half = casts.get(half, ("", 0))
        return full if to == TensorProto.FLOAT and to_half == TensorProto.FLOAT16 else name

    outputs = {v.name for v in graph.output}
    for node in graph.node:
        if node.op_type == "Cast" and node.output[0] in outputs:  # the output keeps its name, so only its source changes
            node.input[0] = node.input[0] if original(node.output[0]) == node.output[0] else casts[node.input[0]][0]
        else:
            node.input[:] = [original(i) for i in node.input]
    needed, nodes = set(outputs), list(graph.node)
    producer = {o: n for n in nodes for o in n.output}
    todo = list(outputs)
    while todo:
        if (node := producer.get(todo.pop())) is not None:
            todo += [i for i in node.input if i and i not in needed]
            needed.update(node.input)
    del graph.node[:]
    made: set[str] = set()
    for i, node in enumerate(nodes):
        if needed.intersection(node.output) and not made.intersection(node.output):  # the converter also repeats casts and node names
            made.update(node.output)
            node.name = f"n{i}_{node.op_type}"
            graph.node.append(node)


def convert_int8(src: Path, dst: Path) -> None:
    """Dynamic quantisation of the linear layers. Convolutions stay FP32 (no fast dynamic INT8 kernel)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(src))
    del model.graph.value_info[:]  # the exporter leaves some outdated shapes here, which the quantiser rejects
    quantize_dynamic(model, str(dst), op_types_to_quantize=["MatMul", "Gemm"], per_channel=True, weight_type=QuantType.QInt8)


# --------------------------------------------------------------------------- ONNX inference


def _numpy(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


class OnnxRecognizerV3:
    """Greedy decoding on an exported bundle. `batch` is a `collate_v3_batch` dict; a missing modality is masked out."""

    def __init__(self, bundle: str | Path, precision: str = "fp32", *, threads: int = 0, providers: Sequence[str] = ("CPUExecutionProvider",)):
        import onnxruntime as ort

        self.dir = Path(bundle)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["format"] != MANIFEST_FORMAT_V3:
            raise ValueError(f"Expected {MANIFEST_FORMAT_V3}, got {self.manifest['format']!r}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sessions = {
            graph: ort.InferenceSession(str(self.dir / meta["file"]), opts, providers=list(providers))
            for graph, meta in self.manifest["files"][precision].items()
        }
        self.cfg = self.manifest["model_config"]
        self.layers, self.heads = self.cfg["decoder_layers"], self.cfg["decoder_heads"]
        self.head_dim = self.cfg["d_model"] // self.heads
        types = {i.name: i.type for i in self.sessions["decoder_step"].get_inputs()}
        self.cache_dtype = np.float16 if types["past_k_0"] == "tensor(float16)" else np.float32

    def encode(self, batch: dict[str, Any]) -> dict[str, np.ndarray]:
        c = self.cfg
        images, points = batch.get("images"), batch.get("chunk_points")
        if images is None and points is None:
            raise ValueError("Must supply images, ink chunks, or both")
        b = len(points if images is None else images)
        if images is None:
            feed = {"images": np.zeros((b, c["vision_in_chans"], c["vision_height"], self.manifest["vision"]["width_buckets"][0]), np.float32),
                    "image_widths": np.zeros(b, np.int64)}
        else:
            widths = batch.get("image_widths")
            feed = {"images": _numpy(images), "image_widths": np.full(b, images.shape[3], np.int64) if widths is None else _numpy(widths)}
        if points is None:
            n, k = 1, c["chunk_size"]
            feed |= {"chunk_points": np.zeros((b, n, k, c["point_dim"]), np.float32), "chunk_point_mask": np.ones((b, n, k), bool),
                     "chunk_meta": np.zeros((b, n, c["chunk_meta_dim"]), np.float32), "chunk_mask": np.ones((b, n), bool)}
        else:
            feed |= {name: _numpy(batch[name]) for name in ("chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")}
        style = batch.get("writer_style")
        feed["writer_style"] = np.zeros((b, c["style_dim"]), np.float32) if style is None else _numpy(style)
        sess = self.sessions["encoder"]
        out = dict(zip((o.name for o in sess.get_outputs()), sess.run(None, feed)))
        return {k: v for k, v in out.items() if k != "memory"}  # the decoder reads the memory only through the cross K/V

    def empty_cache(self, rows: int) -> dict[str, np.ndarray]:
        zero = np.zeros((rows, self.heads, 0, self.head_dim), self.cache_dtype)
        return {name: zero for p in ("past_k", "past_v") for name in _names(p, self.layers)}

    def step(self, token_ids: np.ndarray, position: int, cache: dict, encoded: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """`token_ids [N, S]` at `position` -> (logits `[N, S, V]`, grown cache)."""
        feed = {"token_ids": token_ids.astype(np.int64), "position": np.array([position], np.int64), **cache, **encoded}
        logits, *kv = self.sessions["decoder_step"].run(None, feed)
        return logits, dict(zip(_names("past_k", self.layers) + _names("past_v", self.layers), kv))

    def greedy(self, batch: dict[str, Any], *, max_tokens: int | None = None, trace: dict[str, Any] | None = None) -> list[list[int]]:
        """Same rule as `SharedBidiDecoderV3.decode_greedy_cached`. Token ids per row, up to and including EOS.
        `trace`, if given, receives the per-step logits and timings."""
        c = self.cfg
        t0 = time.perf_counter()
        enc = self.encode(batch)
        t1 = time.perf_counter()
        b = len(enc["memory_mask"])
        cache, cur = self.empty_cache(b), np.full((b, 1), c["bos_l2r_id"], np.int64)
        done, rows, steps = np.zeros(b, bool), [], []
        for pos in range((max_tokens or c["max_tokens"]) - 1):
            logits, cache = self.step(cur, pos, cache, enc)
            nxt = np.where(done, c["pad_id"], logits[:, -1].argmax(-1))
            rows.append(nxt)
            if trace is not None:
                steps.append(logits[:, -1])
            done |= nxt == c["eos_id"]
            if done.all():
                break
            cur = nxt[:, None]
        if trace is not None:
            trace.update(logits=steps, encode_ms=1e3 * (t1 - t0), decode_ms=1e3 * (time.perf_counter() - t1), steps=len(rows))
        return [trim(r, c["eos_id"]) for r in np.stack(rows, 1).tolist()] if rows else [[] for _ in range(b)]

    def lm_scores(self, seq_ids: Any) -> dict[str, np.ndarray]:
        return dict(zip(LM_OUTPUTS, self.sessions["lm"].run(None, {"seq_ids": _numpy(seq_ids)})))

    def latex(self, rows: Sequence[Sequence[int]]) -> list[str]:
        from v3.tokenizer_v3 import LatexTokenizerV3

        tok = LatexTokenizerV3.from_dict(self.manifest["tokenizer"])
        return [tok.decode(list(r)) for r in rows]


def trim(row: Sequence[int], eos: int) -> list[int]:
    row = list(row)
    return row[: row.index(eos) + 1] if eos in row else row


# --------------------------------------------------------------------------- Verification


@torch.inference_mode()
def torch_greedy(model: InkTeXV3Model, batch: dict[str, Any], max_tokens: int | None = None) -> dict[str, Any]:
    """`decode_greedy_cached` that also returns its per-step logits and timings."""
    cfg, dec = model.config, model.decoder
    keys = [k for k in ENCODER_INPUTS if batch.get(k) is not None]
    t0 = time.perf_counter()
    memory, mask, _ = model.encode(**{k: batch[k] for k in keys})
    t1 = time.perf_counter()
    mem_kv, mem_bias = dec._prepare_memory(memory, mask)
    b = len(memory)
    pk, pv = [None] * len(dec.layers), [None] * len(dec.layers)
    cur, done = torch.full((b, 1), cfg.bos_l2r_id), torch.zeros(b, dtype=torch.bool)
    rows, steps = [], []
    for pos in range((max_tokens or cfg.max_tokens) - 1):
        logits, pk, pv = dec._step(cur, pos, pk, pv, mem_kv, mem_bias)
        nxt = logits.argmax(-1).masked_fill(done, cfg.pad_id)
        rows.append(nxt)
        steps.append(logits.numpy())
        done |= nxt.eq(cfg.eos_id)
        if bool(done.all()):
            break
        cur = nxt[:, None]
    return {"tokens": [trim(r, cfg.eos_id) for r in torch.stack(rows, 1).tolist()], "logits": steps, "steps": len(rows),
            "encode_ms": 1e3 * (t1 - t0), "decode_ms": 1e3 * (time.perf_counter() - t1)}


def compare_greedy(ref: dict[str, Any], tokens: list[list[int]], logits: list[np.ndarray]) -> dict[str, Any]:
    """Token match, and the largest logit difference over the steps at which both decoders had seen the same tokens."""
    worst, finite, compared = 0.0, all(np.isfinite(x).all() for x in logits), 0
    for r, (a, b) in enumerate(zip(ref["tokens"], tokens)):
        same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) - 1) + 1
        compared += same
        worst = max(worst, *(float(np.abs(ref["logits"][i][r] - logits[i][r]).max()) for i in range(same)))
    return {"rows": len(tokens), "tokens_match": sum(a == b for a, b in zip(ref["tokens"], tokens)), "tokens_compared": compared,
            "max_abs_logit_diff": worst, "finite": bool(finite)}


def fp16_peaks(bundle: Path, batches: Sequence[dict[str, Any]], *, max_tokens: int | None = None, lm_ids: torch.Tensor | None = None) -> dict[str, Any]:
    """`fp16_peak` of every FP16 graph, on the inputs it sees while decoding `batches`. The decoder is sampled at every eighth step."""
    rec, feeds = OnnxRecognizerV3(bundle, "fp16"), {"encoder": [], "decoder_step": []}

    class Tap:
        def __init__(self, graph: str) -> None:
            self.graph, self.session, self.calls = graph, rec.sessions[graph], 0

        def run(self, names, feed):
            if self.graph == "encoder" or self.calls % 8 == 0:
                feeds[self.graph].append(feed)
            self.calls += 1
            return self.session.run(names, feed)

        def get_outputs(self):
            return self.session.get_outputs()

    rec.sessions |= {graph: Tap(graph) for graph in feeds}
    for batch in batches:
        rec.greedy(batch, max_tokens=max_tokens)
    if lm_ids is not None:
        feeds["lm"] = [{"seq_ids": _numpy(lm_ids)}]
    return {graph: fp16_peak(bundle / rec.manifest["files"]["fp16"][graph]["file"], fed) for graph, fed in feeds.items()}


def verify_bundle(model: InkTeXV3Model, bundle: Path, batches: Sequence[dict[str, Any]], *, max_tokens: int | None = None, threads: int = 0,
                  lm: nn.Module | None = None, lm_ids: torch.Tensor | None = None) -> dict[str, Any]:
    """Greedy PyTorch vs onnxruntime, for every precision in the bundle. Timings are per batch, after one warm-up batch."""
    model.eval()
    torch_greedy(model, batches[0], max_tokens)
    refs = [torch_greedy(model, b, max_tokens) for b in batches]

    def timing(runs: Sequence[dict[str, Any]]) -> dict[str, float]:
        med = lambda xs: round(float(np.median(xs)), 1)  # noqa: E731
        return {"encode_ms_median": med([r["encode_ms"] for r in runs]), "decode_ms_median": med([r["decode_ms"] for r in runs]),
                "ms_per_step": round(sum(r["decode_ms"] for r in runs) / sum(r["steps"] for r in runs), 2),
                "total_ms_median": med([r["encode_ms"] + r["decode_ms"] for r in runs])}

    report: dict[str, Any] = {"batches": len(batches), "torch_cpu": timing(refs), "onnx_cpu": {}}
    if lm is not None:
        with torch.no_grad():
            lm_ref = lm.encode_and_score_sequences(lm_ids)
    manifest_files = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["files"]
    if "fp16" in manifest_files:
        report["largest_fp16_value"] = fp16_peaks(bundle, batches, max_tokens=max_tokens, lm_ids=lm_ids if lm is not None else None)
    for precision in manifest_files:
        rec = OnnxRecognizerV3(bundle, precision, threads=threads)
        rec.greedy(batches[0], max_tokens=max_tokens)
        rows, runs = [], []
        for ref, batch in zip(refs, batches):
            trace: dict[str, Any] = {}
            tokens = rec.greedy(batch, max_tokens=max_tokens, trace=trace)
            rows.append(compare_greedy(ref, tokens, trace.pop("logits")))
            runs.append(trace)
        out = {k: sum(r[k] for r in rows) for k in ("rows", "tokens_match", "tokens_compared")}
        out |= {"max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in rows), "finite": all(r["finite"] for r in rows), **timing(runs)}
        if lm is not None:
            scores = rec.lm_scores(lm_ids)
            out["lm_max_abs_diff"] = max(float(np.abs(scores[k] - lm_ref[k].numpy()).max()) for k in LM_OUTPUTS)
        report["onnx_cpu"][precision] = out
    return report


def check_report(report: dict[str, Any]) -> None:
    """FP32 and FP16 must reproduce every PyTorch token with finite logits and stay within the limits above, and no FP16 tensor may come
    near overflow. INT8 is only reported."""
    for graph, top in report.get("largest_fp16_value", {}).items():
        if not top["value"] < FP16_MAX / FP16_HEADROOM:
            raise AssertionError(f"fp16 {graph}: {top['tensor']} reaches {top['value']:.0f}, too close to {FP16_MAX:.0f}")
    for precision, r in report["onnx_cpu"].items():
        if precision == "int8":
            continue
        bad = [f"{r['rows'] - r['tokens_match']} of {r['rows']} token sequences differ"] if r["tokens_match"] != r["rows"] else []
        bad += [] if r["finite"] else ["non-finite logits"]
        limits = {"max_abs_logit_diff": FP32_ATOL, "lm_max_abs_diff": FP32_ATOL} if precision == "fp32" else {"lm_max_abs_diff": FP16_LM_ATOL}
        bad += [f"{k} {r[k]:.2e} > {limit:.0e}" for k, limit in limits.items() if r.get(k, 0.0) > limit]
        if bad:
            raise AssertionError(f"{precision} ONNX graphs do not match PyTorch: {'; '.join(bad)}")


# --------------------------------------------------------------------------- Bundle


def build_manifest(cfg: InkTeXV3Config, tokenizer: dict[str, Any], files: dict[str, dict[str, Path]], source: dict[str, Any],
                   lm_config: dict[str, Any] | None) -> dict[str, Any]:
    def meta(path: Path) -> dict[str, Any]:
        with path.open("rb") as f:
            return {"file": path.name, "bytes": path.stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}

    return {
        "format": MANIFEST_FORMAT_V3,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "model_config": cfg.to_dict(),
        "lm_config": lm_config,
        "tokenizer": tokenizer,
        "vision": {
            "channels": ["ink intensity", "stroke-order progress (0 for offline images)"], "value_range": [0.0, 1.0],
            "height": cfg.vision_height, "width_buckets": list(WIDTH_BUCKETS_V3), "padding": PADDING_V3,
            "width_multiple": WIDTH_MULTIPLE_V3, "target_glyph_px": TARGET_GLYPH_PX_V3,
        },
        "ink": {**InkPreprocessV2Config().to_dict(), "buckets": list(CHUNK_BUCKETS)},
        "files": {precision: {graph: meta(path) for graph, path in graphs.items()} for precision, graphs in files.items()},
        "verification": None,
    }


def export_bundle_v3(model: InkTeXV3Model, tokenizer: dict[str, Any], output: Path, *, fp16: bool = False, int8: bool = False,
                     lm: nn.Module | None = None, source: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the graphs and `manifest.json` (without verification results). Returns the manifest."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.cpu().float().eval()
    fp32 = {"encoder": output / "encoder.onnx", "decoder_step": output / "decoder_step.onnx"}
    export_encoder(model, fp32["encoder"])
    export_decoder(model, fp32["decoder_step"])
    if lm is not None:
        fp32["lm"] = output / "lm.onnx"
        export_lm(lm.cpu().float().eval(), fp32["lm"])
    files = {"fp32": fp32}
    for precision, wanted, convert in (("fp16", fp16, convert_fp16), ("int8", int8, convert_int8)):
        if wanted:
            files[precision] = {graph: path.with_name(f"{path.stem}_{precision}.onnx") for graph, path in fp32.items()}
            for graph, path in files[precision].items():
                convert(fp32[graph], path)
    manifest = build_manifest(model.config, tokenizer, files, source or {}, lm.cfg.to_dict() if lm is not None else None)
    write_manifest(output, manifest)
    return manifest


def write_manifest(output: Path, manifest: dict[str, Any]) -> None:
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- CLI


def verify_rows(tok: Any, shards: Path | None, count: int) -> list[dict[str, Any]]:
    """`count` human expressions spread over val_crohme and val_mw, or drawn curves (no meaningful LaTeX) when there are no shards."""
    from v3.eval_v3 import load_locked_val_v3

    if shards is None:
        rng = np.random.default_rng(0)
        t = np.linspace(0, 6, 40)
        return [{"id": f"curves:{i}", "target": "", "strokes": [
            np.stack([30 * j + 8 * np.cos(t * rng.uniform(0.5, 1)), 10 * np.sin(t * rng.uniform(0.5, 1))], 1).astype(np.float32)
            for j in range(3 + 4 * i)]} for i in range(count)]
    out = []
    for split, k in (("val_crohme", count - count // 2), ("val_mw", count // 2)):
        rows = load_locked_val_v3(shards, split, tok, need_vision=True, need_strokes=True) if k else []
        out += [rows[int(i)] for i in np.linspace(0, len(rows) - 1, k + 2)[1:-1]]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="any inktex-v3-checkpoint-v1 file")
    p.add_argument("--output", type=Path, required=True, help="bundle folder")
    p.add_argument("--lm-checkpoint", type=Path, help="LatexPriorV4 checkpoint, exported as lm.onnx")
    p.add_argument("--fp16", action="store_true", help="also write FP16 graphs")
    p.add_argument("--int8", action="store_true", help="also write INT8 (dynamic, linear layers only) graphs")
    p.add_argument("--verify", action="store_true", help="greedy-decode with PyTorch and onnxruntime on CPU and compare")
    p.add_argument("--verify-shards", type=Path, help="v3/v4 shards folder with val_crohme and val_mw; default: drawn curves")
    p.add_argument("--verify-count", type=int, default=5)
    p.add_argument("--threads", type=int, default=0, help="onnxruntime threads for --verify (0 = its default)")
    args = p.parse_args(argv)
    if args.verify_count < 1:
        p.error("--verify-count must be at least 1")

    model, tok, payload = load_v3_checkpoint(args.checkpoint, "cpu")
    if payload.get("lora_enabled"):
        model.merge_lora_()
    lm = None
    if args.lm_checkpoint:
        from v4.latex_prior_v4 import load_latex_prior_v4, pack_l2r_r2l_batch

        lm, _ = load_latex_prior_v4(args.lm_checkpoint, torch.device("cpu"))
        if lm.cfg.vocab_size != model.config.vocab_size:
            p.error(f"The LM has {lm.cfg.vocab_size} tokens, the model {model.config.vocab_size}")

    def source(path: Path) -> dict[str, str]:
        with path.open("rb") as f:
            return {"file": path.name, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}

    src = {"checkpoint": source(args.checkpoint), "stage": payload.get("stage"), "global_step": payload.get("global_step"),
           "parameters": model.parameter_summary()["total"], "lm_checkpoint": source(args.lm_checkpoint) if args.lm_checkpoint else None}
    manifest = export_bundle_v3(model, tok.to_dict(), args.output, fp16=args.fp16, int8=args.int8, lm=lm, source=src)
    for precision, graphs in manifest["files"].items():
        print(f"[export_v3] {precision}: " + ", ".join(f"{g} {m['bytes'] / 1e6:.1f} MB" for g, m in graphs.items()), flush=True)
    if not args.verify:
        return

    from v3.eval_v3 import featurize_eval_rows
    from v3.tokenizer_v3 import safe_standardize_v3

    rows = verify_rows(tok, args.verify_shards, args.verify_count)
    batches = [featurize_eval_rows([r], use_vision=True, use_strokes=True, pad_id=tok.pad_id) for r in rows]
    lm_ids = None
    if lm is not None:
        bodies = [tok.encode_body(safe_standardize_v3(r["target"])) or [tok.unk_id + 1] for r in rows]
        lm_ids = pack_l2r_r2l_batch(bodies)[0]
    report = verify_bundle(model, args.output, batches, threads=args.threads, lm=lm, lm_ids=lm_ids)
    report["inputs"] = [r["id"] for r in rows]
    manifest["verification"] = report
    write_manifest(args.output, manifest)
    print(json.dumps(report, indent=2), flush=True)
    check_report(report)
    print("[export_v3] onnxruntime matches PyTorch", flush=True)


if __name__ == "__main__":
    main()
