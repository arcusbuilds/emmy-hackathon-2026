"""Local contract checks; run GPU correctness with submit.py --compiler compile.py."""

import json
import math
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph
from emmy.compiler.ir.axis import Axis, Dim
from emmy.compiler.ir.expr import BinaryExpr, Literal, TernaryExpr, Var
from emmy.compiler.ir.kernel.ir import Smem, Sync, Tile, TreeHalve, WarpShuffle
from emmy.compiler.ir.stmt import Accum, Assign, Cond, Init, Let, Load, Loop, StridedLoop, Write

from compile import Compiler, compile_file
from submit import post, RUNNER


ROOT = Path(__file__).resolve().parent
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


class CompilerTests(unittest.TestCase):
    def emitter(self):
        source = next((ROOT / "problems/p00_scalar_add").glob("*.ir.json"))
        graph = Graph.from_dict(json.loads(source.read_text()))
        return Compiler(graph, graph.nodes["add"].op, {})

    def test_constant_index_arithmetic_wraps_signed_32_bits(self):
        compiler = self.emitter()
        self.assertEqual(compiler.integer("+", "2147483647", 1), "-2147483648")
        self.assertEqual(compiler.integer("*", "1073741824", 4), "0")
        self.assertEqual(compiler.integer("-", "-2147483648", 1), "2147483647")

    def test_unrolling_is_bounded_to_small_leaf_loops(self):
        leaf = (Let("value", Literal(3.0), F32),)
        for extent, body, expanded in ((8, leaf, True), (65, leaf, False),
                                      (4, (Loop(Axis("j", Dim(8)), leaf),), False)):
            with self.subTest(extent=extent, nested=body != leaf):
                compiler = self.emitter()
                compiler.loop(Loop(Axis("i", Dim(extent)), body, unroll=True))
                ptx = "\n".join(compiler.lines)
                self.assertEqual("bra " not in ptx, expanded)
                self.assertLess(len(ptx), 10000)

    def compile(self, path):
        return subprocess.run(
            [sys.executable, str(ROOT / "compile.py"), str(path)],
            capture_output=True, text=True, timeout=30,
        )

    def test_every_public_kernel_compiles(self):
        for path in sorted((ROOT / "problems").glob("*/*.ir.json")):
            with self.subTest(kernel=path):
                result = self.compile(path)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.startswith(".version"))
                self.assertIn(".entry " + path.name.removesuffix(".ir.json"), result.stdout)
                self.assertTrue(result.stdout.isascii())

    def test_metadata_parameter_order_is_authoritative(self):
        source = ROOT / "problems/p00_scalar_add"
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            ir = next(source.glob("*.ir.json"))
            (target / ir.name).write_bytes(ir.read_bytes())
            meta = json.loads((source / "meta.json").read_text())
            meta["kernels"][0]["arg_order"].reverse()
            (target / "meta.json").write_text(json.dumps(meta))
            result = self.compile(target / ir.name)
            self.assertEqual(result.returncode, 0, result.stderr)
            signature = result.stdout.split(".entry", 1)[1].split(")", 1)[0]
            positions = [signature.index("param_" + n) for n in meta["kernels"][0]["arg_order"]]
            self.assertEqual(positions, sorted(positions))

    def test_missing_metadata_fails_without_partial_ptx(self):
        source = next((ROOT / "problems/p00_scalar_add").glob("*.ir.json"))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / source.name
            target.write_bytes(source.read_bytes())
            result = self.compile(target)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("meta.json", result.stderr)

    def test_invalid_metadata_has_no_ptx(self):
        source = ROOT / "problems/p00_scalar_add"
        ir = next(source.glob("*.ir.json"))
        for case in ("duplicate_argument", "missing_argument", "missing_entry", "duplicate_entry",
                     "duplicate_descriptor", "wrong_shape", "wrong_dtype"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                (path / ir.name).write_bytes(ir.read_bytes())
                meta = json.loads((source / "meta.json").read_text())
                kernel = meta["kernels"][0]
                if case == "duplicate_argument":
                    kernel["arg_order"].append(kernel["arg_order"][0])
                elif case == "missing_argument":
                    kernel["args"].pop()
                elif case == "missing_entry":
                    kernel["entry"] = "different_entry"
                elif case == "duplicate_entry":
                    meta["kernels"].append(kernel.copy())
                elif case == "duplicate_descriptor":
                    kernel["args"].append(kernel["args"][0].copy())
                elif case == "wrong_shape":
                    kernel["args"][0]["shape"] = [1]
                else:
                    kernel["args"][0]["dtype"] = "i32"
                (path / "meta.json").write_text(json.dumps(meta))
                result = self.compile(path / ir.name)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertTrue(result.stderr.startswith("compile.py:"), result.stderr)

    def test_insufficient_dynamic_shared_memory_has_no_ptx(self):
        source = ROOT / "problems/m01_matmul_512"
        ir = next(source.glob("*.ir.json"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / ir.name).write_bytes(ir.read_bytes())
            meta = json.loads((source / "meta.json").read_text())
            meta["kernels"][0]["smem_bytes"] = 73727
            (path / "meta.json").write_text(json.dumps(meta))
            result = self.compile(path / ir.name)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("Shared storage requires 73728 bytes", result.stderr)


@unittest.skipUnless(GPU, "enable hosted GPU checks with --gpu")
class GPUVariants(unittest.TestCase):
    def check_problem_inputs(
        self, problem: str, inputs: dict[str, np.ndarray], expected: dict[str, np.ndarray],
        *, warmup: int = 0, iters: int = 1,
    ) -> dict[str, np.ndarray]:
        source = ROOT / "problems" / problem
        meta = json.loads((source / "meta.json").read_text())
        kernel, = meta["kernels"]
        ptx = compile_file(source / (kernel["entry"] + ".ir.json"))
        compiled = post(RUNNER, "/compile", {"ptx": ptx})
        self.assertTrue(compiled.get("ok"), compiled)
        args = {arg["name"]: dict(arg) for arg in kernel["args"]}
        for name, values in inputs.items():
            self.assertEqual(tuple(args[name]["shape"]), values.shape)
            args[name].pop("seed", None)
            args[name]["data"] = values.ravel().tolist()
        request = {
            "cubin_id": compiled["cubin_id"], "entry": kernel["entry"],
            "grid": kernel["grid"], "block": kernel["block"],
            "smem_bytes": kernel["smem_bytes"], "zero_outputs": kernel["zero_outputs"],
            "args": [args[name] for name in kernel["arg_order"]],
            "warmup": warmup, "iters": iters,
            "max_return": sum(ref.size for ref in expected.values()),
        }
        for _ in range(60):
            result = post(RUNNER, "/run", request)
            if result.get("stage") != "busy":
                break
            time.sleep(2)
        self.assertTrue(result.get("ok"), result)
        outputs = {}
        for name, ref in expected.items():
            output = result["outputs"][name]
            self.assertFalse(output["truncated"])
            self.assertEqual(tuple(output["shape"]), ref.shape)
            got = np.asarray(output["values"], dtype=np.float32).reshape(ref.shape)
            np.testing.assert_allclose(got, ref, rtol=meta["rtol"], atol=meta["atol"])
            outputs[name] = got
        return outputs

    def check_kernel(self, body, shape, expected, block=64, grid=1, reverse=False, inputs=None):
        source = ROOT / "problems/p00_scalar_add"
        graph = Graph.from_dict(json.loads(next(source.glob("*.ir.json")).read_text()))
        for name in ("x0", "x1", "add"):
            node = graph.nodes[name]
            dims = expected.shape if name == "add" else shape
            tensor = replace(node.outputs[0], shape=tuple(Dim(n) for n in dims))
            graph.nodes[name] = replace(node, outputs=(tensor,))
        graph.nodes["add"] = replace(graph.nodes["add"], op=replace(
            graph.nodes["add"].op, name="unseen_kernel", body=body,
        ))
        meta = json.loads((source / "meta.json").read_text())
        meta.update(rtol=1e-5, atol=1e-5)
        kernel = meta["kernels"][0]
        kernel.update(entry="unseen_kernel", block=[block, 1, 1], grid=[grid, 1, 1])
        for arg in kernel["args"]:
            arg["shape"] = list(expected.shape if arg["name"] == "add" else shape)
            if inputs is not None and arg["name"] in inputs:
                arg.pop("seed", None)
                arg["data"] = inputs[arg["name"]].ravel().tolist()
        if reverse:
            kernel["args"].reverse()
            kernel["arg_order"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "unseen_kernel.ir.json").write_text(json.dumps(graph.to_dict(), default=repr))
            (path / "meta.json").write_text(json.dumps(meta))
            np.savez(path / "expected.npz", add=np.asarray(expected, dtype=np.float32))
            result = subprocess.run(
                [sys.executable, str(ROOT / "submit.py"), tmp, "--compiler", str(ROOT / "compile.py")],
                capture_output=True, text=True, timeout=360,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_changed_shape_entry_operation_and_argument_order(self):
        n = 134
        source = next((ROOT / "problems/p00_scalar_add").glob("*.ir.json"))
        graph = Graph.from_dict(json.loads(source.read_text()))
        tile = graph.nodes["add"].op.body[0]
        body = tuple(replace(s, op="subtract") if isinstance(s, Assign) else s for s in tile.body)
        tile = replace(tile, axes=(Axis("a0", Dim(n // 2)),), body=body)
        x, y = (np.random.default_rng(seed).standard_normal(n).astype(np.float32) for seed in (0, 1))
        self.check_kernel((tile,), (n,), x - y, grid=math.ceil(n / 128), reverse=True)

    def test_partial_warp_reductions_and_warp_barrier(self):
        for extent, block in ((23, 8), (1, 8), (7, 8), (31, 32), (33, 32), (129, 32)):
            x = np.random.default_rng(0).standard_normal(extent).astype(np.float32)
            for op, expected in (("add", x.sum()), ("maximum", x.max()), ("minimum", x.min())):
                with self.subTest(extent=extent, block=block, op=op):
                    combine = (Assign("acc", op, ("acc", "other"), F32),)
                    body = (
                        StridedLoop(Axis("j", Dim(extent)), Var("i"), Literal(block, "int"), (
                            Load("value", "x0", (Var("j"),), dtype=F32),
                            Accum("acc", "value", op, F32),
                        )),
                        Sync(warp=True),
                        WarpShuffle(("acc",), ("other",), combine, block, F32),
                        Cond(BinaryExpr("==", Var("i"), Literal(0, "int")), (
                            Write("add", (), "acc", value_dtype=F32),
                        )),
                    )
                    self.check_kernel((Tile((Axis("i", Dim(block)),), body, block_threads=block),),
                                      (extent,), np.asarray(expected), block=block)

    def test_softmax_large_finite_inputs(self):
        for alternating in (False, True):
            with self.subTest(alternating=alternating):
                x = np.full((64, 256), 80, dtype=np.float32)
                if alternating:
                    x[:, ::2] = -80
                shifted = x.astype(np.float64) - x.max(axis=1, keepdims=True)
                exp = np.exp(shifted)
                expected = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
                result = self.check_problem_inputs("f02_row_softmax", {"x": x}, {"softmax": expected})
                got = result["softmax"]
                self.assertTrue(np.isfinite(got).all())
                self.assertEqual(got.shape, expected.shape)
                np.testing.assert_allclose(got, expected, rtol=0.001, atol=1e-5)
                np.testing.assert_allclose(got.sum(axis=1), 1.0, rtol=0, atol=1e-5)

    def test_atomic_matmul_repeated_launches(self):
        inputs = {"x0": np.ones((128, 256), dtype=np.float32),
                  "x1": np.ones((256, 64), dtype=np.float32)}
        expected = {"matmul": np.full((128, 64), 256, dtype=np.float32)}
        self.check_problem_inputs("m02_matmul_rect", inputs, expected, warmup=2, iters=3)

    def test_common_elementwise_variants(self):
        signed = np.array([-80, -10, -1, -1e-6, 0, 1e-6, 1, 10, 80], dtype=np.float32)
        positive = np.array([1e-6, 0.1, 0.5, 1, 2, 10, 80], dtype=np.float32)
        cases = (
            ("exp_fast", signed, np.exp), ("exp2", signed, np.exp2),
            ("log", positive, np.log), ("log2", positive, np.log2),
            ("log10", positive, np.log10), ("rsqrt", positive, lambda x: 1 / np.sqrt(x)),
            ("tanh", signed, np.tanh),
            ("sigmoid", signed, lambda x: 1 / (1 + np.exp(-x))),
            ("silu", signed, lambda x: x / (1 + np.exp(-x))),
        )
        for op, x, reference in cases:
            with self.subTest(op=op):
                body = (
                    Load("x", "x0", (Var("i"),), dtype=F32),
                    Assign("y", op, ("x",), F32),
                    Write("add", (Var("i"),), "y", value_dtype=F32),
                )
                self.check_kernel((Tile((Axis("i", Dim(x.size)),), body),), x.shape,
                                  reference(x.astype(np.float64)).astype(np.float32), inputs={"x0": x})

    def test_nested_loop_seeds_and_preserved_outer_accumulator(self):
        x = np.random.default_rng(0).standard_normal(21).astype(np.float32)
        index = BinaryExpr("+", BinaryExpr("*", Var("k"), Literal(7, "int")), Var("j"))
        body = (
            Init("total", 10, dtype=F32),
            Loop(Axis("k", Dim(3)), (
                Loop(Axis("j", Dim(7)), (
                    Load("value", "x0", (index,), dtype=F32),
                    Accum("subtotal", "value", "add", F32),
                ), unroll=True),
                Accum("total", "subtotal", "add", F32),
            ), seed=False, unroll=True),
            Write("add", (), "total", value_dtype=F32),
        )
        self.check_kernel((Tile((), body),), (21,), np.asarray(x.sum() + 10), block=1)

    def test_unrolled_strided_loop_preserves_seed_and_outer_binding(self):
        x = np.arange(11, dtype=np.float32)
        body = (
            Init("total", 10, dtype=F32),
            Let("value", Literal(3.0), F32),
            StridedLoop(Axis("j", Dim(11)), Literal(1, "int"), Literal(3, "int"), (
                Load("value", "x0", (Var("j"),), dtype=F32),
                Accum("total", "value", "add", F32),
            ), end=Literal(10, "int"), seed=False, unroll=True),
            Assign("result", "add", ("total", "value"), F32),
            Write("add", (), "result", value_dtype=F32),
        )
        self.check_kernel((Tile((), body),), x.shape, np.asarray(25.0), block=1, inputs={"x0": x})

    def test_segmented_shared_tree(self):
        x = np.random.default_rng(0).standard_normal((8, 8)).astype(np.float32)
        combine = (Assign("acc", "add", ("acc", "other"), F32),)
        body = (
            Smem("scratch", (8, 8)),
            Load("acc", "x0", (Var("t"), Var("j")), dtype=F32),
            Write("scratch", (Var("t"), Var("j")), "acc", value_dtype=F32),
            Sync(),
            TreeHalve(("scratch",), ("acc",), ("other",), combine, 8, "t", F32, inner=("j", 8)),
            Cond(BinaryExpr("==", Var("t"), Literal(0, "int")), (
                Write("add", (Var("j"),), "acc", value_dtype=F32),
            )),
        )
        self.check_kernel((Tile((Axis("t", Dim(8)), Axis("j", Dim(8))), body),),
                          (8, 8), x.sum(axis=0))

    def test_block_scopes_do_not_clobber_outer_values(self):
        shadow = (Let("value", Literal(99.0), F32),)
        body = (
            Let("value", Literal(3.0), F32),
            Loop(Axis("j", Dim(2)), shadow),
            Cond(Literal(1, "int"), shadow, shadow),
            Write("add", (), "value", value_dtype=F32),
        )
        self.check_kernel((Tile((), body),), (1,), np.asarray(3.0), block=1)

    def test_numeric_expressions_and_predicate_ternary(self):
        condition = TernaryExpr(
            Literal(1, "int"),
            BinaryExpr("<", Literal(1, "int"), Literal(2, "int")),
            BinaryExpr("<", Literal(3, "int"), Literal(2, "int")),
        )
        body = (
            Let("value", BinaryExpr("+", Literal(1.5), Literal(2.5)), F32),
            Let("index", BinaryExpr("//", Literal(1, "int"), Literal(2, "int")), "int"),
            Cond(BinaryExpr("&&", Literal(1, "int"), condition), (
                Write("add", (Var("index"),), "value", value_dtype=F32),
            )),
        )
        self.check_kernel((Tile((), body),), (1,), np.asarray(4.0), block=1)


if __name__ == "__main__":
    unittest.main()
