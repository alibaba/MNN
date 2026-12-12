#!/usr/bin/env python3
"""Regression test for the FuseTransformerC4 projection-fusion switches.

The pass rewrites the main graph and every subgraph. --transformerFuseGateUpProj=0
must be honoured in both: llmexport splices one subgraph per MoE expert into the
model, and an expert body is exactly the SwiGLU gate/up pattern the pass matches,
so a leak there silently fuses projections that --lora_split needs kept apart.

Builds a minimal graph carrying the SwiGLU pattern in the main graph AND in a
subgraph, then converts it twice. The flag-on run is the control: it must produce
FusedLinear in both places, otherwise the fixture no longer matches the pattern
and the flag-off assertion would pass vacuously.

It also converts a two-block LFM3-style decoder (a short_conv block and a
head-gated attention block, both with sandwich norms) and checks that the
hidden-state C4 region takes both blocks, and a four-block short_conv decoder
whose third block cannot match, where the other three blocks must still fuse.

Usage: testTransformerC4Switches.py [path/to/MNNConvert]
"""

import json
import os
import subprocess
import sys
import tempfile

# Reshape dims[1] must be positive and a multiple of 4 (matchPreConvertFromConv).
HIDDEN = 8
INTER = 8


def _conv(name, src, dst, in_ch, out_ch, seed):
    # Distinct weights per member: FuseDupOp runs in the same pass list and would
    # merge two byte-identical convolutions, dissolving the group under test.
    weight = [((i * 7 + seed) % 13) * 0.03125 for i in range(in_ch * out_ch)]
    bias = [(seed + i) * 0.0625 for i in range(out_ch)]
    return {
        "type": "Convolution",
        "name": name,
        "inputIndexes": [src],
        "outputIndexes": [dst],
        "main_type": "Convolution2D",
        "main": {
            "common": {
                "kernelX": 1, "kernelY": 1, "strideX": 1, "strideY": 1,
                "padX": 0, "padY": 0, "dilateX": 1, "dilateY": 1,
                "group": 1, "outputCount": out_ch, "inputCount": in_ch,
                "relu": False, "relu6": False, "padMode": "CAFFE",
            },
            "weight": weight,
            "bias": bias,
        },
        "defaultDimentionFormat": "NCHW",
    }


def _reshape(name, src, dst, dims):
    return {
        "type": "Reshape", "name": name,
        "inputIndexes": [src], "outputIndexes": [dst],
        "main_type": "Reshape", "main": {"dims": dims, "dimType": "NCHW"},
        "defaultDimentionFormat": "NCHW",
    }


def _convert(name, src, dst, source, dest):
    return {
        "type": "ConvertTensor", "name": name,
        "inputIndexes": [src], "outputIndexes": [dst],
        "main_type": "TensorConvertInfo", "main": {"source": source, "dest": dest},
        "defaultDimentionFormat": "NCHW",
    }


def _unary(name, src, dst, op):
    return {
        "type": "UnaryOp", "name": name,
        "inputIndexes": [src], "outputIndexes": [dst],
        "main_type": "UnaryOp", "main": {"opType": op, "T": "DT_FLOAT"},
        "defaultDimentionFormat": "NCHW",
    }


def _mul(name, a, b, dst):
    return {
        "type": "BinaryOp", "name": name,
        "inputIndexes": [a, b], "outputIndexes": [dst],
        "main_type": "BinaryOp",
        "main": {"opType": "MUL", "T": "DT_FLOAT", "activationType": 0},
        "defaultDimentionFormat": "NCHW",
    }


def build_swiglu(prefix, first_tensor, input_index):
    """SwiGLU gate/up cluster: the exact shape fuseGateUpProjGroups matches.

        x -> Reshape[-1,H,1,1] -> Convert(NCHW->NC4HW4) -+-> conv_gate -> Convert -> Reshape3d -> SILU -+-> MUL -> ABS
                                                         +-> conv_up   -> Convert -> Reshape3d --------+

    The MUL output must not be a graph output (the matcher rejects that), hence
    the trailing ABS. Returns (ops, tensor_names, output_tensor_index).
    """
    t = first_tensor
    def new(label):
        nonlocal t
        t += 1
        return t

    packed = new("packed")        # Reshape [-1,H,1,1]
    c4 = new("c4")                # NCHW -> NC4HW4
    gate_c = new("gate_conv")
    up_c = new("up_conv")
    gate_n = new("gate_nchw")
    up_n = new("up_nchw")
    gate_r = new("gate_3d")
    up_r = new("up_3d")
    silu = new("silu")
    mul = new("mul")
    out = new("out")

    ops = [
        _reshape(prefix + "reshape_in", input_index, packed, [-1, HIDDEN, 1, 1]),
        _convert(prefix + "to_c4", packed, c4, "NCHW", "NC4HW4"),
        _conv(prefix + "gate_proj", c4, gate_c, HIDDEN, INTER, seed=1),
        _conv(prefix + "up_proj", c4, up_c, HIDDEN, INTER, seed=5),
        _convert(prefix + "gate_to_nchw", gate_c, gate_n, "NC4HW4", "NCHW"),
        _reshape(prefix + "gate_view", gate_n, gate_r, [1, -1, INTER]),
        _convert(prefix + "up_to_nchw", up_c, up_n, "NC4HW4", "NCHW"),
        _reshape(prefix + "up_view", up_n, up_r, [1, -1, INTER]),
        _unary(prefix + "silu", gate_r, silu, "SILU"),
        _mul(prefix + "mul", silu, up_r, mul),
        _unary(prefix + "sink", mul, out, "ABS"),
    ]
    names = [prefix + n for n in ["packed", "c4", "gate_conv", "up_conv", "gate_nchw",
                                  "up_nchw", "gate_3d", "up_3d", "silu", "mul", "out"]]
    return ops, names, out


def build_model():
    # Main graph: Input at tensor 0, cluster on tensors 1..11.
    tensors = ["input"]
    ops = [{
        "type": "Input", "name": "input", "outputIndexes": [0],
        "main_type": "Input",
        "main": {"dims": [1, 1, HIDDEN], "dtype": "DT_FLOAT", "dformat": "NCHW"},
        "defaultDimentionFormat": "NCHW",
    }]
    main_ops, main_names, main_out = build_swiglu("main_", 0, 0)
    ops += main_ops
    tensors += main_names

    # Subgraph: its own tensor space, Input at 0.
    sub_tensors = ["sub_input"]
    sub_ops = [{
        "type": "Input", "name": "sub_input", "outputIndexes": [0],
        "main_type": "Input",
        "main": {"dims": [1, 1, HIDDEN], "dtype": "DT_FLOAT", "dformat": "NCHW"},
        "defaultDimentionFormat": "NCHW",
    }]
    s_ops, s_names, s_out = build_swiglu("sub_", 0, 0)
    sub_ops += s_ops
    sub_tensors += s_names

    return {
        "oplists": ops,
        "tensorName": tensors,
        "tensorNumber": len(tensors),
        "sourceType": "TENSORFLOW",
        "bizCode": "test",
        "outputName": [tensors[main_out]],
        "subgraphs": [{
            "name": "/expert/0_0",
            "inputs": [0],
            "outputs": [s_out],
            "tensors": sub_tensors,
            "nodes": sub_ops,
        }],
    }


def _op(kind, name, inputs, outputs, main_type=None, main=None):
    op = {"type": kind, "name": name, "inputIndexes": inputs, "outputIndexes": outputs,
          "defaultDimentionFormat": "NCHW"}
    if main_type is not None:
        op["main_type"] = main_type
        op["main"] = main
    return op


class _Graph:
    def __init__(self):
        self.ops = []
        self.tensors = []

    def tensor(self, name):
        self.tensors.append(name)
        return len(self.tensors) - 1

    def emit(self, kind, name, inputs, main_type=None, main=None, outputs=1):
        outs = [self.tensor(name if outputs == 1 else "%s:%d" % (name, i)) for i in range(outputs)]
        self.ops.append(_op(kind, name, inputs, outs, main_type, main))
        return outs[0] if outputs == 1 else outs

    def input(self, name, dims):
        return self.emit("Input", name, [], "Input", {"dims": dims, "dtype": "DT_FLOAT", "dformat": "NCHW"})

    def add(self, op):
        self.ops.append(op)
        return op["outputIndexes"][0]

    def norm(self, name, x):
        return self.emit("LayerNorm", name, [x], "LayerNorm",
                         {"axis": [-1], "epsilon": 1e-6, "gamma": [1.0] * HIDDEN, "useRMSNorm": True})

    def binary(self, name, op, a, b):
        return self.emit("BinaryOp", name, [a, b], "BinaryOp", {"opType": op, "T": "DT_FLOAT", "activationType": 0})

    def to_c4(self, name, x, ch):
        r = self.add(_reshape(name + "/pre_reshape", x, self.tensor(name + "/pre_reshape"), [-1, ch, 1, 1]))
        return self.add(_convert(name + "/pre_convert", r, self.tensor(name + "/pre_convert"), "NCHW", "NC4HW4"))

    def linear(self, name, c4, in_ch, out_ch, seed, view=None):
        c = self.add(_conv(name, c4, self.tensor(name), in_ch, out_ch, seed))
        n = self.add(_convert(name + "/post_convert", c, self.tensor(name + "/post_convert"), "NC4HW4", "NCHW"))
        return self.add(_reshape(name + "/post_reshape", n, self.tensor(name + "/post_reshape"),
                                 view or [1, -1, out_ch]))


# LFM3 attention: 2 query heads and 1 kv head of size 4, so q and o_proj span HIDDEN.
HEADS = 2
HEAD_DIM = 4


def _short_conv(g, p, xn, conv_weight):
    qkv = g.linear(p + "in_proj", g.to_c4(p + "in_proj", xn, HIDDEN), HIDDEN, 3 * HIDDEN, seed=2)
    t = g.emit("Permute", p + "permute", [qkv], "Permute", {"dims": [0, 2, 1]})
    a = g.emit("LinearAttention", p + "conv", [t, conv_weight], "LinearAttentionParam",
               {"attn_type": "short_conv", "num_k_heads": 1, "num_v_heads": 1,
                "head_k_dim": HIDDEN, "head_v_dim": HIDDEN})
    v = g.add(_reshape(p + "conv_view", a, g.tensor(p + "conv_view"), [1, -1, HIDDEN]))
    return g.linear(p + "out_proj", g.to_c4(p + "out_proj", v, HIDDEN), HIDDEN, HIDDEN, seed=3)


def _gated_attention(g, p, xn, rope_inputs):
    c4 = g.to_c4(p + "qkv", xn, HIDDEN)
    q = g.linear(p + "q_proj", c4, HIDDEN, HEADS * HEAD_DIM, seed=4)
    k = g.linear(p + "k_proj", c4, HIDDEN, HEAD_DIM, seed=6)
    v = g.linear(p + "v_proj", c4, HIDDEN, HEAD_DIM, seed=8)
    gate = g.linear(p + "head_gate_proj", c4, HIDDEN, HEADS, seed=9, view=[-1, 1])
    qr, kr = g.emit("RoPE", p + "rope", [q, k] + rope_inputs[:2], "RoPEParam",
                    {"rope_cut_head_dim": HEAD_DIM, "num_head": HEADS, "kv_num_head": 1, "head_dim": HEAD_DIM},
                    outputs=2)
    a = g.emit("Attention", p + "attention", [qr, kr, v, rope_inputs[2]], "AttentionParam", {"kv_cache": True})
    # Per-head gate: view per head, MUL by sigmoid(gate), view back with a runtime shape.
    heads = g.add(_reshape(p + "head_view", a, g.tensor(p + "head_view"), [-1, HEAD_DIM]))
    gated = g.binary(p + "head_gate", "MUL", heads, g.add(_unary(p + "sigmoid", gate, g.tensor(p + "sigmoid"),
                                                                  "SIGMOID")))
    shape = g.emit("Shape", p + "shape", [xn])
    back = g.emit("Reshape", p + "head_back", [gated, shape], "Reshape", {"dims": [], "dimType": "NCHW"})
    return g.linear(p + "o_proj", g.to_c4(p + "o_proj", back, HIDDEN), HIDDEN, HIDDEN, seed=10)


def _sandwich_block(g, p, x, mixer, detour=False):
    """LFM3 block: each branch output is normalized before its residual Add.

    detour puts an op between the post-mixer norm and the Add, which the region matcher rejects.
    """
    h = g.norm(p + "post_mixer_norm", mixer(g, p, g.norm(p + "input_norm", x)))
    if detour:
        h = g.add(_unary(p + "detour", h, g.tensor(p + "detour"), "NEG"))
    x = g.binary(p + "add", "ADD", x, h)
    c4 = g.to_c4(p + "mlp", g.norm(p + "pre_ffn_norm", x), HIDDEN)
    gate = g.linear(p + "gate_proj", c4, HIDDEN, INTER, seed=11)
    up = g.linear(p + "up_proj", c4, HIDDEN, INTER, seed=12)
    m = g.binary(p + "mlp_mul", "MUL", g.add(_unary(p + "silu", gate, g.tensor(p + "silu"), "SILU")), up)
    d = g.linear(p + "down_proj", g.to_c4(p + "down_proj", m, INTER), INTER, HIDDEN, seed=13)
    return g.binary(p + "add_1", "ADD", x, g.norm(p + "post_ffn_norm", d))


def build_lfm3_model(partial=False):
    g = _Graph()
    x = g.input("hidden", [1, 1, HIDDEN])
    conv_weight = g.input("conv_weight", [HIDDEN, 3])
    short_conv = lambda g, p, xn: _short_conv(g, p, xn, conv_weight)
    if partial:
        # Two linked blocks, one block the matcher rejects, then one more block.
        for i in range(4):
            x = _sandwich_block(g, "/blocks.%d/" % i, x, short_conv, detour=(i == 2))
    else:
        rope_inputs = [g.input("rope_cos", [1, 1, HEAD_DIM]), g.input("rope_sin", [1, 1, HEAD_DIM]),
                       g.input("mask", [1, 1, 1, 1])]
        x = _sandwich_block(g, "/blocks.0/", x, short_conv)
        x = _sandwich_block(g, "/blocks.1/", x, lambda g, p, xn: _gated_attention(g, p, xn, rope_inputs))
    out = g.add(_unary("sink", x, g.tensor("sink"), "ABS"))
    return {
        "oplists": g.ops,
        "tensorName": g.tensors,
        "tensorNumber": len(g.tensors),
        "sourceType": "TENSORFLOW",
        "bizCode": "test",
        "outputName": [g.tensors[out]],
    }


def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(r.stdout.decode("utf-8", "replace"))
        raise SystemExit("command failed: " + " ".join(cmd))
    return r.stdout.decode("utf-8", "replace")


def count_fused(graph):
    main = sum(1 for o in graph["oplists"] if o["type"] == "FusedLinear")
    sub = 0
    for sg in graph.get("subgraphs", []):
        sub += sum(1 for o in sg.get("nodes", []) if o["type"] == "FusedLinear")
    return main, sub, len(graph.get("subgraphs", []))


def convert(mnnconvert, workdir, model, tag, gate_up_flag=1):
    src = os.path.join(workdir, tag + ".json")
    with open(src, "w") as f:
        json.dump(model, f)

    staged = os.path.join(workdir, tag + "_staged.mnn")
    run([mnnconvert, "-f", "JSON", "--modelFile", src, "--MNNModel", staged])

    # FuseTransformerC4 only runs for MNN -> MNN at optimizeLevel 1 (cli.cpp).
    opt = os.path.join(workdir, tag + "_opt.mnn")
    log = run([mnnconvert, "-f", "MNN", "--modelFile", staged, "--MNNModel", opt,
               "--optimizeLevel=1", "--transformerFuseC4=1",
               "--transformerFuseGateUpProj=%d" % gate_up_flag])

    dumped = opt + ".json"
    run([mnnconvert, "-f", "MNN", "--modelFile", opt, "--JsonFile", dumped, "--mnn2json"])
    with open(dumped) as f:
        return json.load(f), log


def main():
    mnnconvert = sys.argv[1] if len(sys.argv) > 1 else "./MNNConvert"
    if not os.path.exists(mnnconvert):
        raise SystemExit("MNNConvert not found: " + mnnconvert)
    failures = []
    with tempfile.TemporaryDirectory() as workdir:
        on_main, on_sub, on_n = count_fused(convert(mnnconvert, workdir, build_model(), "on", 1)[0])
        off_main, off_sub, off_n = count_fused(convert(mnnconvert, workdir, build_model(), "off", 0)[0])
        lfm3, lfm3_log = convert(mnnconvert, workdir, build_lfm3_model(), "lfm3")
        partial, partial_log = convert(mnnconvert, workdir, build_lfm3_model(partial=True), "partial")

    print("flag=1: main FusedLinear=%d, subgraph FusedLinear=%d (%d subgraphs)"
          % (on_main, on_sub, on_n))
    print("flag=0: main FusedLinear=%d, subgraph FusedLinear=%d (%d subgraphs)"
          % (off_main, off_sub, off_n))

    # Controls: without these the flag-off assertions below are vacuous.
    if on_n != 1 or off_n != 1:
        failures.append("subgraph did not survive conversion")
    if on_main != 1:
        failures.append("control failed: flag=1 did not fuse the main graph, "
                        "so the fixture no longer matches fuseGateUpProjGroups")
    if on_sub != 1:
        failures.append("control failed: flag=1 did not fuse the subgraph")

    # The regression: 899c1ea41 built subgraph graphs without the switches, so
    # they took the constructor's `= true` defaults and fused regardless.
    if off_sub != 0:
        failures.append("--transformerFuseGateUpProj=0 ignored inside subgraphs")
    if off_main != 0:
        failures.append("--transformerFuseGateUpProj=0 ignored in the main graph")

    # LFM3: an unmatched block keeps its projections' convert/reshape pairs and its residual Adds.
    def count(graph):
        ops = graph["oplists"]
        adds = sum(1 for o in ops if o["type"] == "BinaryOp" and o["main"]["opType"] == "ADD")
        return ops, adds, sum(1 for o in ops if o["type"] == "ConvertTensor")
    ops, adds, converts = count(lfm3)
    print("lfm3: %d ops, %d ADD, %d ConvertTensor" % (len(ops), adds, converts))
    if "matched only" in lfm3_log:
        failures.append("LFM3 sandwich-norm blocks not matched by the hidden-state C4 region")
    # Left: region entry/exit and head_gate_proj's post convert, o_proj's pre convert.
    if converts != 4:
        failures.append("LFM3 expected 4 ConvertTensor, got %d" % converts)
    # Every residual Add but the last folds into a binary LayerNorm or FusedLinear.
    if adds != 1:
        failures.append("LFM3 expected 1 residual ADD, got %d" % adds)
    # The head gate's view-back read its shape from the input norm, which is now C4.
    back = [o for o in ops if o["name"] == "/blocks.1/head_back"]
    if len(back) != 1 or len(back[0]["inputIndexes"]) != 1:
        failures.append("LFM3 head gate view-back still reads a runtime shape")

    # Blocks 0-1 and block 3 form two runs, each with its own entry and exit convert. Block 2
    # keeps 6 converts and both Adds; each run keeps its last Add (unfused: 36 converts, 8 Adds).
    ops, adds, converts = count(partial)
    print("partial: %d ops, %d ADD, %d ConvertTensor" % (len(ops), adds, converts))
    if "matched only 3 / 4" not in partial_log:
        failures.append("partial LFM3 expected 3 of 4 blocks matched")
    if converts != 10 or adds != 4:
        failures.append("partial LFM3 expected 10 ConvertTensor and 4 ADD, got %d and %d" % (converts, adds))

    # 10 assertions: 2 controls (subgraph survives, flag=1 fuses both), the
    # 2 flag=0 checks, 4 LFM3 checks and 2 partial LFM3 checks. Reported the way the CI summary collects results.
    total = 10
    for f in failures:
        print("FAIL: " + f)
    print('TEST_NAME_MODULE: FuseTransformerC4 开关测试\n'
          'TEST_CASE_AMOUNT_MODULE: {"blocked":0,"failed":%d,"passed":%d,"skipped":0}\n'
          % (len(failures), total - len(failures)))
    print('TEST_CASE={"name":"FuseTransformerC4 融合开关测试","failed":%d,"passed":%d}\n'
          % (len(failures), total - len(failures)))
    if failures:
        return 1
    print("PASS: gate/up fusion switch honoured in both the main graph and subgraphs; LFM3 blocks fused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
