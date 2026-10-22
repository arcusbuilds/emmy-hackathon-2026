#!/usr/bin/env python3
"""Lower Emmy's typed Kernel IR directly to PTX; no CUDA renderer or nvcc."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import struct
import sys

from emmy.compiler.graph import Graph
from emmy.compiler.ir.expr import BinaryExpr, Literal, TernaryExpr, Var
from emmy.compiler.ir.kernel.ir import (
    CpAsyncCommit, CpAsyncCopy, CpAsyncWait, KernelOp, Smem, Sync,
    Tile, TreeHalve, WarpShuffle,
)
from emmy.compiler.ir.stmt import Accum, Assign, Cond, Init, Let, Load, Loop, StridedLoop, Write


def identifier(name):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"Invalid PTX identifier: {name!r}")
    return name


def dtype(value):
    name = getattr(value, "name", value) or "f32"
    name = {"float": "f32", "int": "s32", "i32": "s32"}.get(name, name)
    # shortcut: scalar arithmetic is f32/i32; add typed lowering if evaluation adds other dtypes.
    if name not in ("f32", "s32"):
        raise NotImplementedError(f"Unsupported dtype: {name}")
    return name


def literal(value, ty):
    if ty == "f32":
        return "0f" + struct.pack(">f", float(value)).hex().upper()
    return str(int(value))


def walk(body):
    for statement in body:
        yield statement
        for child in statement.nested():
            yield from walk(child)


class Compiler:
    def __init__(self, graph, kernel, meta):
        self.kernel, self.meta = kernel, meta
        self.lines = []
        self.counts = Counter()
        self.label_count = 0
        self.values = {}
        self.shapes = {}
        self.types = {}
        self.buffers = {}
        self.shared = {}
        self.declarations = []
        self.merge_states = set()
        for node in graph.nodes.values():
            for tensor in node.outputs:
                self.shapes[tensor.name] = tuple(d.as_static() for d in tensor.shape)
                self.types[tensor.name] = dtype(tensor.dtype)

    def emit(self, line):
        self.lines.append("    " + line)

    def reg(self, ty):
        prefix = {"f32": "f", "s32": "r", "u32": "r", "u64": "rd", "pred": "p"}[ty]
        self.counts[prefix] += 1
        return f"%{prefix}{self.counts[prefix]}"

    def bind(self, name, ty="f32"):
        if name not in self.values:
            self.values[name] = (self.reg(ty), ty)
        reg, actual = self.values[name]
        if actual != ty:
            raise ValueError(f"Type mismatch for {name}: {actual} versus {ty}")
        return reg

    def label(self):
        self.label_count += 1
        return f"L{self.label_count}"

    def instr(self, instruction, *args, ty="s32"):
        result = self.reg(ty)
        self.emit(f"{instruction} {', '.join(map(str, (result, *args)))};")
        return result

    def integer(self, op, a, b):
        if op in ("+", "-", "*") and all(re.fullmatch(r"-?\d+", str(v)) for v in (a, b)):
            x, y = int(a), int(b)
            value = {"+": x + y, "-": x - y, "*": x * y}[op]
            return str((value + 2**31) % 2**32 - 2**31)
        instruction = {"+": "add.s32", "-": "sub.s32", "*": "mul.lo.s32",
                       "/": "div.s32", "//": "div.s32", "%": "rem.s32", "&": "and.b32",
                       "|": "or.b32", "^": "xor.b32", ">>": "shr.s32", "<<": "shl.b32"}[op]
        return self.instr(instruction, a, b)

    def expr(self, expr):
        if isinstance(expr, Var):
            return self.values[expr.name]
        if isinstance(expr, Literal):
            ty = dtype(expr.dtype)
            return literal(expr.value, ty), ty
        if isinstance(expr, BinaryExpr):
            if expr.op in ("&&", "||"):
                a, b = self.predicate(expr.left), self.predicate(expr.right)
                op = "and" if expr.op == "&&" else "or"
                return self.instr(f"{op}.pred", a, b, ty="pred"), "pred"
            a, ta = self.expr(expr.left)
            b, tb = self.expr(expr.right)
            if ta != tb:
                raise ValueError(f"Mixed expression types: {ta}, {tb}")
            if expr.op in ("==", "!=", "<", "<=", ">", ">="):
                cmp = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[expr.op]
                return self.instr(f"setp.{cmp}.{ta}", a, b, ty="pred"), "pred"
            if ta == "f32" and expr.op in ("+", "-", "*", "/"):
                op = {"+": "add", "-": "sub", "*": "mul", "/": "div"}[expr.op]
                return self.instr(f"{op}.rn.f32", a, b, ty=ta), ta
            if ta != "s32":
                raise NotImplementedError(f"Index arithmetic on {ta}")
            return self.integer(expr.op, a, b), ta
        if isinstance(expr, TernaryExpr):
            pred = self.predicate(expr.cond)
            a, ta = self.expr(expr.if_true)
            b, tb = self.expr(expr.if_false)
            if ta != tb:
                raise ValueError("Ternary branches have different types")
            if ta == "pred":
                yes = self.instr("and.pred", pred, a, ty="pred")
                inverse = self.instr("not.pred", pred, ty="pred")
                no = self.instr("and.pred", inverse, b, ty="pred")
                return self.instr("or.pred", yes, no, ty="pred"), "pred"
            return self.instr(f"selp.{ta}", a, b, pred, ty=ta), ta
        raise NotImplementedError(f"Unsupported expression: {type(expr).__name__}")

    def predicate(self, expr):
        reg, ty = self.expr(expr)
        return reg if ty == "pred" else self.instr(f"setp.ne.{ty}", reg, literal(0, ty), ty="pred")

    def index(self, name, indices):
        if not indices:
            return "0"
        if len(indices) == 1:
            return self.expr(indices[0])[0]
        shape = self.shapes[name]
        if len(shape) != len(indices):
            raise ValueError(f"Index rank does not match {name}'s shape")
        offset = self.expr(indices[0])[0]
        for size, idx in zip(shape[1:], indices[1:], strict=True):
            offset = self.integer("+", self.integer("*", offset, size), self.expr(idx)[0])
        return offset

    def address(self, name, index, extra=0):
        base, space = self.buffers[name]
        if extra:
            index = self.integer("+", index, extra)
        if space == "shared":
            offset = self.integer("*", index, 4)
            return self.instr("add.u32", base, offset), space
        offset = self.instr("mul.wide.s32", index, 4, ty="u64")
        return self.instr("add.u64", base, offset, ty="u64"), space

    def load(self, name, buf, offset, ty, update=False):
        address, space = self.address(buf, offset)
        if not update:
            self.values[name] = (self.reg(ty), ty)
        self.emit(f"ld.{space}.{ty} {self.bind(name, ty)}, [{address}];")

    def store(self, buf, offset, value, ty, atomic=False):
        address, space = self.address(buf, offset)
        if atomic:
            self.emit(f"red.{space}.add.{ty} [{address}], {value};")
        else:
            self.emit(f"st.{space}.{ty} [{address}], {value};")

    def compute(self, name, op, args, ty, update=False):
        operands = []
        for arg in args:
            reg, source_ty = self.values[arg]
            if source_ty != ty:
                conversion = "cvt.rn.f32.s32" if ty == "f32" else "cvt.rzi.s32.f32"
                reg = self.instr(conversion, reg, ty=ty)
            operands.append(reg)
        if not update:
            self.values[name] = (self.reg(ty), ty)
        result = self.bind(name, ty)
        simple = {"add": "add", "subtract": "sub", "multiply": "mul",
                  "divide": "div", "maximum": "max", "minimum": "min", "copy": "mov",
                  "negative": "neg", "abs": "abs"}
        if op in simple:
            ins = simple[op]
            if ty == "f32" and op in ("add", "subtract", "multiply", "divide"):
                ins += ".rn"
            elif ty == "s32" and op == "multiply":
                ins += ".lo"
            self.emit(f"{ins}.{ty} {result}, {', '.join(operands)};")
        elif ty == "f32" and op in ("exp", "exp_fast", "exp2", "log", "log2", "log10",
                                    "sqrt", "rsqrt", "reciprocal", "relu", "tanh", "sigmoid", "silu"):
            a, = operands
            one = literal(1, ty)
            if op in ("exp", "exp_fast"):
                exponent = self.instr("mul.rn.f32", a, literal(math.log2(math.e), ty), ty=ty)
                self.emit(f"ex2.approx.f32 {result}, {exponent};")
            elif op == "exp2":
                self.emit(f"ex2.approx.f32 {result}, {a};")
            elif op in ("log", "log2", "log10"):
                logarithm = self.instr("lg2.approx.f32", a, ty=ty)
                factor = {"log": math.log(2), "log2": 1, "log10": math.log10(2)}[op]
                self.emit(f"mul.rn.f32 {result}, {logarithm}, {literal(factor, ty)};")
            elif op == "sqrt":
                self.emit(f"sqrt.rn.f32 {result}, {a};")
            elif op == "rsqrt":
                root = self.instr("sqrt.rn.f32", a, ty=ty)
                self.emit(f"div.rn.f32 {result}, {one}, {root};")
            elif op == "reciprocal":
                self.emit(f"div.rn.f32 {result}, {one}, {a};")
            elif op == "relu":
                self.emit(f"max.f32 {result}, {a}, {literal(0, ty)};")
            else:
                # Exponentiate a nonpositive argument to avoid overflow in saturated activations.
                magnitude = self.instr("abs.f32", a, ty=ty)
                factor = -math.log2(math.e) * (2 if op == "tanh" else 1)
                exponent = self.instr("mul.rn.f32", magnitude, literal(factor, ty), ty=ty)
                exponential = self.instr("ex2.approx.f32", exponent, ty=ty)
                denominator = self.instr("add.rn.f32", one, exponential, ty=ty)
                if op == "tanh":
                    numerator = self.instr("sub.rn.f32", one, exponential, ty=ty)
                    quotient = self.instr("div.rn.f32", numerator, denominator, ty=ty)
                    self.emit(f"copysign.f32 {result}, {a}, {quotient};")
                else:
                    positive = self.instr("setp.ge.f32", a, literal(0, ty), ty="pred")
                    numerator = self.instr("selp.f32", one, exponential, positive, ty=ty)
                    sigmoid = self.instr("div.rn.f32", numerator, denominator, ty=ty)
                    instruction = "mul.rn.f32" if op == "silu" else "mov.f32"
                    suffix = f", {a}" if op == "silu" else ""
                    self.emit(f"{instruction} {result}, {sigmoid}{suffix};")
        else:
            raise NotImplementedError(f"Unsupported operation: {op} ({ty})")

    def barrier(self, barrier_id=0, count=None, warp=False):
        if warp:
            mask = self.instr("activemask.b32", ty="u32")
            self.emit(f"bar.warp.sync {mask};")
        else:
            suffix = f", {count}" if count is not None else ""
            self.emit(f"bar.sync {barrier_id}{suffix};")

    def loop(self, statement):
        outer = self.values.copy()
        carried = {}
        for child in statement.body:
            if isinstance(child, Accum) and child.name not in carried:
                ty = dtype(child.dtype)
                if statement.seed:
                    if child.op.identity is None:
                        raise ValueError(f"No identity for {child.op.name}")
                    self.values[child.name] = (self.reg(ty), ty)
                    self.emit(f"mov.{ty} {self.values[child.name][0]}, {literal(child.op.identity, ty)};")
                carried[child.name] = self.values[child.name]
        if isinstance(statement, StridedLoop):
            start = self.expr(statement.start)[0]
            step = self.expr(statement.step)[0]
            end = self.expr(statement.end)[0] if statement.end is not None else str(statement.axis.extent.as_static())
        else:
            start, step, end = "0", "1", str(statement.axis.extent.as_static())
        children = list(walk(statement.body))
        if (statement.unroll and len(children) <= 32
                and not any(isinstance(child, (Loop, StridedLoop)) for child in children)
                and all(re.fullmatch(r"-?\d+", str(v)) for v in (start, step, end))
                and int(step) > 0):
            iterations = range(int(start), int(end), int(step))
            if len(iterations) <= 64:
                seeded = self.values.copy()
                for coordinate in iterations:
                    self.values = seeded.copy()
                    self.values[statement.axis.name] = (str(coordinate), "s32")
                    self.body(statement.body)
                self.values = {**outer, **carried}
                return
        iv = self.reg("s32")
        self.values[statement.axis.name] = (iv, "s32")
        self.emit(f"mov.s32 {iv}, {start};")
        begin, done = self.label(), self.label()
        self.emit(f"{begin}:")
        pred = self.instr("setp.ge.s32", iv, end, ty="pred")
        self.emit(f"@{pred} bra {done};")
        self.body(statement.body)
        self.emit(f"add.s32 {iv}, {iv}, {step};")
        self.emit(f"bra {begin};")
        self.emit(f"{done}:")
        self.values = {**outer, **carried}

    def shuffle(self, statement):
        length = statement.length
        if length < 1 or length > 32 or length & (length - 1):
            raise ValueError("WarpShuffle length must be a power of two <= 32")
        mask = self.reg("u32")
        self.emit(f"activemask.b32 {mask};")
        step = length // 2
        ty = dtype(statement.dtype)
        while step:
            outer = self.values.copy()
            for name, other in zip(statement.state, statement.state_b, strict=True):
                bits = self.instr("mov.b32", self.values[name][0])
                shuffled = self.instr("shfl.sync.bfly.b32", bits, step, "0x1f", mask)
                self.values[other] = (self.reg(ty), ty)
                self.emit(f"mov.b32 {self.values[other][0]}, {shuffled};")
            self.combine(statement)
            self.values = outer
            step //= 2

    def combine(self, statement):
        previous = self.merge_states
        self.merge_states = set(statement.state)
        self.body(statement.combine_states)
        self.merge_states = previous

    def tree(self, statement):
        length = statement.length
        if length < 1 or length & (length - 1):
            raise ValueError("TreeHalve length must be a power of two")
        tid = self.values[statement.tid_var][0]
        root, scale = "0", 1
        if statement.inner is not None:
            inner, scale = statement.inner
            root = self.values[inner][0]
        slot = self.integer("+", self.integer("*", tid, scale), root)
        ty = dtype(statement.dtype)
        step = length // 2
        while step:
            outer = self.values.copy()
            done = self.label()
            pred = self.instr("setp.ge.s32", tid, step, ty="pred")
            self.emit(f"@{pred} bra {done};")
            # Warp partials have one slot per warp; only its leader writes that slot.
            if statement.tid_var == "warp" and statement.inner is None:
                nonleader = self.instr("setp.ne.s32", self.values["lane"][0], 0, ty="pred")
                self.emit(f"@{nonleader} bra {done};")
            other_slot = self.integer("+", slot, step * scale)
            for buf, name, other in zip(statement.bufs, statement.state, statement.state_b, strict=True):
                self.load(name, buf, slot, ty)
                self.load(other, buf, other_slot, ty)
            self.combine(statement)
            for buf, name in zip(statement.bufs, statement.state, strict=True):
                self.store(buf, slot, self.values[name][0], ty)
            self.emit(f"{done}:")
            self.barrier(statement.barrier_id, statement.barrier_count)
            self.values = outer
            step //= 2
        for buf, name in zip(statement.bufs, statement.state, strict=True):
            self.load(name, buf, root, ty, update=True)
        # Everyone must read the root before a later loop iteration can reuse the scratch.
        self.barrier(statement.barrier_id, statement.barrier_count)

    def statement(self, statement):
        if isinstance(statement, Tile):
            outer = self.values.copy()
            if statement.aux_threads:
                raise NotImplementedError("Auxiliary producer threads are outside the scalar compiler")
            gid = self.instr("mad.lo.s32", self.block, self.threads, self.tid)
            done = self.label()
            pred = self.instr("setp.ge.s32", gid, statement.n_elements, ty="pred")
            self.emit(f"@{pred} bra {done};")
            stride = statement.n_elements
            # Raster order is a locality hint; row-major order covers the same tile coordinates.
            for axis, extent in zip(statement.axes, statement.extents, strict=True):
                stride //= extent
                coord = self.integer("%", self.integer("/", gid, stride), extent)
                self.values[axis.name] = (coord, "s32")
            self.body(statement.body)
            self.emit(f"{done}:")
            self.values = outer
        elif isinstance(statement, (Loop, StridedLoop)):
            self.loop(statement)
        elif isinstance(statement, Load):
            ty = dtype(statement.dtype)
            offset = self.index(statement.input, statement.index)
            for i, name in enumerate(statement.names):
                index = self.integer("+", offset, i) if i else offset
                self.load(name, statement.input, index, ty)
        elif isinstance(statement, Write):
            if statement.swizzle != "NONE":
                raise NotImplementedError("Swizzled scalar stores")
            ty = dtype(statement.value_dtype)
            offset = self.index(statement.output, statement.index)
            for i, name in enumerate(statement.values):
                value, actual = self.values[name]
                if actual != ty:
                    raise ValueError(f"Store type mismatch for {name}")
                index = self.integer("+", offset, i) if i else offset
                self.store(statement.output, index, value, ty, statement.atomic)
        elif isinstance(statement, Assign):
            self.compute(statement.name, statement.op.name, statement.args, dtype(statement.dtype),
                         update=statement.name in self.merge_states)
        elif isinstance(statement, Accum):
            self.compute(statement.name, statement.op.name, (statement.base or statement.name, statement.value),
                         dtype(statement.dtype), update=True)
        elif isinstance(statement, (Let, Init)):
            ty = dtype(statement.dtype)
            if isinstance(statement, Init):
                source = literal(statement.identity, ty)
            else:
                source, actual = self.expr(statement.value)
                if actual != ty:
                    if isinstance(statement.value, Literal):
                        source = literal(statement.value.value, ty)
                    else:
                        raise ValueError(f"Let type mismatch for {statement.name}")
            self.values[statement.name] = (self.reg(ty), ty)
            self.emit(f"mov.{ty} {self.values[statement.name][0]}, {source};")
        elif isinstance(statement, Cond):
            outer = self.values.copy()
            otherwise, done = self.label(), self.label()
            self.emit(f"@!{self.predicate(statement.cond)} bra {otherwise};")
            self.body(statement.body)
            self.emit(f"bra {done};")
            self.emit(f"{otherwise}:")
            self.values = outer.copy()
            self.body(statement.else_body)
            self.emit(f"{done}:")
            self.values = outer
        elif isinstance(statement, Smem):
            pass  # Declared and addressed in the prologue, including declarations nested in loops.
        elif isinstance(statement, Sync):
            self.barrier(statement.barrier_id, statement.count, statement.warp)
        elif isinstance(statement, WarpShuffle):
            self.shuffle(statement)
        elif isinstance(statement, TreeHalve):
            self.tree(statement)
        elif isinstance(statement, CpAsyncCopy):
            if statement.swizzle != "NONE":
                raise NotImplementedError("Swizzled asynchronous copies")
            if statement.nbytes not in (4, 8, 16):
                raise ValueError("cp.async requires 4, 8 or 16 bytes")
            offset = self.index(statement.smem, statement.smem_index)
            if statement.lane_index is not None:
                offset = self.integer("+", offset, self.index(statement.smem, statement.lane_index))
            dst, _ = self.address(statement.smem, offset)
            src, _ = self.address(statement.src, self.index(statement.src, statement.src_index))
            cache = "cg" if statement.nbytes == 16 else "ca"
            self.emit(f"cp.async.{cache}.shared.global [{dst}], [{src}], {statement.nbytes};")
        elif isinstance(statement, CpAsyncCommit):
            self.emit("cp.async.commit_group;")
        elif isinstance(statement, CpAsyncWait):
            if not 0 <= statement.group <= 7:
                raise ValueError("cp.async.wait_group must be between 0 and 7")
            self.emit(f"cp.async.wait_group {statement.group};")
        else:
            raise NotImplementedError(f"Unsupported statement: {type(statement).__name__}")

    def body(self, body):
        for statement in body:
            self.statement(statement)

    def compile(self):
        entry = identifier(self.kernel.name)
        order = self.meta["arg_order"]
        if len(order) != len(set(order)):
            raise ValueError("Duplicate parameter in arg_order")
        args = {arg["name"]: arg for arg in self.meta["args"]}
        if len(args) != len(self.meta["args"]):
            raise ValueError("Duplicate argument descriptor")
        if set(order) != set(args):
            raise ValueError("arg_order does not match metadata args")
        params = []
        for name in order:
            identifier(name)
            if args[name].get("scalar"):
                raise NotImplementedError("Runtime scalar parameters are not used by the challenge")
            if name not in self.shapes:
                raise ValueError(f"Unknown parameter {name}")
            shape = tuple(args[name]["shape"])
            # The runner represents some rank-zero outputs as one-element buffers.
            scalar_buffer = not self.shapes[name] and shape == (1,)
            if shape != self.shapes[name] and not scalar_buffer:
                raise ValueError(f"Metadata shape does not match IR for {name}")
            if dtype(args[name]["dtype"]) != self.types[name]:
                raise ValueError(f"Metadata dtype does not match IR for {name}")
            params.append(f"    .param .u64 param_{name}")
            reg = self.instr("ld.param.u64", f"[param_{name}]", ty="u64")
            ptr = self.instr("cvta.to.global.u64", reg, ty="u64")
            self.buffers[name] = (ptr, "global")
        if self.kernel.serial:
            raise NotImplementedError("Serial launch axes")
        for s in walk(self.kernel.body):
            if isinstance(s, Smem):
                identifier(s.name)
                if s.name in self.shared and self.shared[s.name] != s:
                    raise ValueError(f"Conflicting shared declarations: {s.name}")
                self.shared[s.name] = s
        offsets, size = {}, 0
        for name, s in self.shared.items():
            self.shapes[name] = tuple(s.extents)
            self.types[name] = dtype(s.dtype)
            align = max(4, s.align)
            size = (size + align - 1) // align * align
            offsets[name] = size
            size += math.prod(s.extents) * 4
        dynamic = size > 48 * 1024
        if dynamic:
            if size > self.meta["smem_bytes"]:
                raise ValueError(f"Shared storage requires {size} bytes, launch provides {self.meta['smem_bytes']}")
            self.declarations.append(".extern .shared .align 16 .b8 shared_pool[];")
            pool = self.instr("mov.u32", "shared_pool")
        for i, (name, s) in enumerate(self.shared.items()):
            symbol = f"shared_{i}"
            if dynamic:
                reg = self.instr("add.u32", pool, offsets[name])
            else:
                self.declarations.append(f".shared .align {max(4, s.align)} .b8 {symbol}[{math.prod(s.extents) * 4}];")
                reg = self.instr("mov.u32", symbol)
            self.buffers[name] = (reg, "shared")
        self.tid = self.instr("mov.u32", "%tid.x")
        self.block = self.instr("mov.u32", "%ctaid.x")
        self.threads = self.instr("mov.u32", "%ntid.x")
        self.values["lane"] = (self.integer("&", self.tid, 31), "s32")
        self.values["warp"] = (self.instr("shr.u32", self.tid, 5), "s32")
        self.body(self.kernel.body)
        self.emit("ret;")
        declarations = [f"    .reg .{ty} %{prefix}<{self.counts[prefix] + 1}>;"
                        for prefix, ty in (("p", "pred"), ("r", "b32"), ("rd", "b64"), ("f", "f32"))
                        if self.counts[prefix]]
        return "\n".join([
            ".version 8.0", ".target sm_89", ".address_size 64", "",
            *self.declarations, "", f".visible .entry {entry}(", ",\n".join(params), ")", "{",
            *declarations, *self.lines, "}", "",
        ])


def compile_file(path):
    path = Path(path)
    graph = Graph.from_dict(json.loads(path.read_text(encoding="utf-8")))
    kernels = [node.op for node in graph.nodes.values() if isinstance(node.op, KernelOp)]
    if len(kernels) != 1:
        raise ValueError(f"Expected one KernelOp, found {len(kernels)}")
    kernel, = kernels
    metadata = json.loads(path.with_name("meta.json").read_text(encoding="utf-8"))
    launches = [k for k in metadata["kernels"] if k["entry"] == kernel.name]
    if len(launches) != 1:
        raise ValueError(f"Expected one metadata entry for {kernel.name}")
    return Compiler(graph, kernel, launches[0]).compile()


def main():
    if len(sys.argv) != 2:
        print("usage: python compile.py path/to/kernel.ir.json", file=sys.stderr)
        return 2
    try:
        ptx = compile_file(sys.argv[1])
    except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as exc:
        print(f"compile.py: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(ptx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
