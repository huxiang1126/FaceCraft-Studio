"""Turn Google's selfie_multiclass_256x256.tflite into an ONNX file FaceCraft Studio can run.

    python tools/convert_occlusion.py selfie_multiclass_256x256.tflite models/selfie_multiclass_256x256.onnx

Only the dozen layer types this one model uses are supported. Needs `onnx` and `numpy`.
"""

import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ADD, CONV, DEPTHWISE, MUL, RESHAPE, BILINEAR, SOFTMAX, TRANSPOSE, TRANSPOSE_CONV, SUM, NEAREST = (
    0, 3, 4, 18, 22, 23, 25, 39, 67, 74, 97)


class Table:
    """The little of the FlatBuffers format that reading a model needs."""

    def __init__(self, buf, pos):
        self.buf, self.pos = buf, pos
        self.vt = pos - struct.unpack_from("<i", buf, pos)[0]
        self.size = struct.unpack_from("<H", buf, self.vt)[0]

    def _slot(self, i):
        k = 4 + 2 * i
        return struct.unpack_from("<H", self.buf, self.vt + k)[0] if k < self.size else 0

    def _follow(self, p):
        return p + struct.unpack_from("<I", self.buf, p)[0]

    def value(self, i, fmt, default=0):
        o = self._slot(i)
        return struct.unpack_from("<" + fmt, self.buf, self.pos + o)[0] if o else default

    def table(self, i):
        o = self._slot(i)
        return Table(self.buf, self._follow(self.pos + o)) if o else None

    def _vector(self, i):
        o = self._slot(i)
        if not o:
            return 0, 0
        q = self._follow(self.pos + o)
        return struct.unpack_from("<I", self.buf, q)[0], q + 4

    def tables(self, i):
        n, q = self._vector(i)
        return [Table(self.buf, self._follow(q + 4 * k)) for k in range(n)]

    def array(self, i, dtype):
        n, q = self._vector(i)
        return np.frombuffer(self.buf, dtype, n, q) if n else np.empty(0, dtype)


def convert(src, dst):
    buf = open(src, "rb").read()
    model = Table(buf, struct.unpack_from("<I", buf, 0)[0])
    codes = [max(c.value(0, "b"), c.value(3, "i")) for c in model.tables(1)]
    graph = model.tables(2)[0]
    tensors, buffers = graph.tables(0), model.tables(4)
    shape = [t.array(0, "<i4").tolist() for t in tensors]
    nodes, inits, const, count = [], [], {}, [0]

    for i, t in enumerate(tensors):
        raw = buffers[t.value(2, "I")].array(0, "u1")
        if len(raw):
            dtype = {0: "<f4", 1: "<f2", 2: "<i4"}[t.value(1, "b")]
            const[i] = np.frombuffer(raw.tobytes(), dtype).reshape(shape[i])

    def add_const(value):
        count[0] += 1
        name = f"c{count[0]}"
        inits.append(numpy_helper.from_array(np.ascontiguousarray(value), name))
        return name

    def emit(op, inputs, out=None, **attrs):
        count[0] += 1
        out = out or f"n{count[0]}"
        nodes.append(helper.make_node(op, inputs, [out], **attrs))
        return out

    def ref(i):
        return add_const(const[i].astype(np.float32)) if i in const else f"t{i}"

    def activate(x, kind, out):
        if kind == 0:
            return emit("Identity", [x], out)
        if kind == 1:
            return emit("Relu", [x], out)
        if kind == 3:
            return emit("Clip", [x, add_const(np.float32(0)), add_const(np.float32(6))], out)
        raise ValueError(f"activation {kind}")

    def same_pads(size, kernel, stride, dilation):
        begin, end = [], []
        for n, k, s, d in zip(size, kernel, stride, dilation):
            total = max((-(-n // s) - 1) * s + (k - 1) * d + 1 - n, 0)
            begin.append(total // 2)
            end.append(total - total // 2)
        return begin + end

    nchw, nhwc = [0, 3, 1, 2], [0, 2, 3, 1]
    for op in graph.tables(3):
        code, opt = codes[op.value(0, "I")], op.table(4)
        ins, out_id = op.array(1, "<i4").tolist(), op.array(2, "<i4").tolist()[0]
        out = f"t{out_id}"
        if code in (CONV, DEPTHWISE):
            deep = code == DEPTHWISE
            w = const[ins[1]].astype(np.float32).transpose(3, 0, 1, 2) if deep \
                else const[ins[1]].astype(np.float32).transpose(0, 3, 1, 2)
            stride = [opt.value(2, "i", 1), opt.value(1, "i", 1)]
            first = 5 if deep else 4
            dilation = [opt.value(first + 1, "i", 1), opt.value(first, "i", 1)]
            kernel = list(w.shape[2:])
            pads = same_pads(shape[ins[0]][1:3], kernel, stride, dilation) if opt.value(0, "b") == 0 else [0] * 4
            args = [emit("Transpose", [ref(ins[0])], perm=nchw), add_const(w)]
            if len(ins) > 2 and ins[2] >= 0:
                args.append(ref(ins[2]))
            y = emit("Conv", args, strides=stride, dilations=dilation, pads=pads, kernel_shape=kernel,
                     group=shape[ins[0]][3] if deep else 1)
            activate(emit("Transpose", [y], perm=nhwc), opt.value(4 if deep else 3, "b"), out)
        elif code == TRANSPOSE_CONV:
            w = const[ins[1]].astype(np.float32).transpose(3, 0, 1, 2)
            stride = [opt.value(2, "i", 1), opt.value(1, "i", 1)]
            if list(w.shape[2:]) != stride:
                raise ValueError("only non-overlapping transposed convolutions are supported")
            args = [emit("Transpose", [ref(ins[2])], perm=nchw), add_const(w)]
            if len(ins) > 3 and ins[3] >= 0:
                args.append(ref(ins[3]))
            y = emit("ConvTranspose", args, strides=stride, kernel_shape=stride)
            activate(emit("Transpose", [y], perm=nhwc), opt.value(3, "b"), out)
        elif code in (ADD, MUL):
            y = emit("Add" if code == ADD else "Mul", [ref(ins[0]), ref(ins[1])])
            activate(y, opt.value(0, "b") if opt else 0, out)
        elif code == RESHAPE:
            emit("Reshape", [ref(ins[0]), add_const(np.array(shape[out_id], np.int64))], out)
        elif code == TRANSPOSE:
            emit("Transpose", [ref(ins[0])], out, perm=const[ins[1]].tolist())
        elif code == SOFTMAX:
            emit("Softmax", [ref(ins[0])], out, axis=-1)
        elif code == SUM:
            emit("ReduceSum", [ref(ins[0]), add_const(const[ins[1]].astype(np.int64).reshape(-1))], out,
                 keepdims=int(opt.value(0, "b")))
        elif code in (BILINEAR, NEAREST):
            scale = np.array([1, 1] + [b / a for a, b in zip(shape[ins[0]][1:3], shape[out_id][1:3])], np.float32)
            half = opt.value(3 if code == BILINEAR else 1, "b")
            attrs = dict(coordinate_transformation_mode="half_pixel" if half else "asymmetric")
            if code == BILINEAR:
                attrs["mode"] = "linear"
            else:
                attrs.update(mode="nearest", nearest_mode="round_prefer_ceil" if half else "floor")
            y = emit("Resize", [emit("Transpose", [ref(ins[0])], perm=nchw), "", add_const(scale)], **attrs)
            emit("Transpose", [y], out, perm=nhwc)
        else:
            raise ValueError(f"unsupported layer type {code}")

    a, b = int(graph.array(1, "<i4")[0]), int(graph.array(2, "<i4")[0])
    result = helper.make_model(
        helper.make_graph(
            nodes, "selfie_multiclass",
            [helper.make_tensor_value_info(f"t{a}", TensorProto.FLOAT, shape[a])],
            [helper.make_tensor_value_info(f"t{b}", TensorProto.FLOAT, shape[b])], inits),
        opset_imports=[helper.make_opsetid("", 17)], producer_name="facecraft-studio")
    result.ir_version = 8
    onnx.checker.check_model(result)
    onnx.save(result, dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
    print("saved", sys.argv[2])
