"""Offline unit tests for JitWrapper build flow, init_ffts, and bf16/f16 ABI."""

import ctypes
import inspect
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


def _ensure_mlir_available():
    """Install a minimal fake ``mlir`` package only when real MLIR is absent."""
    try:
        import mlir.ir  # noqa: F401

        return False
    except ModuleNotFoundError:
        pass

    mlir_mod = types.ModuleType("mlir")
    ir_mod = types.ModuleType("mlir.ir")
    dialects_mod = types.ModuleType("mlir.dialects")
    func_mod = types.ModuleType("mlir.dialects.func")
    arith_mod = types.ModuleType("mlir.dialects.arith")
    scf_mod = types.ModuleType("mlir.dialects.scf")
    pto_mod = types.ModuleType("mlir.dialects.pto")

    class _FakeContext:
        current = None
        _stack = []

        def __enter__(self):
            type(self)._stack.append(type(self).current)
            type(self).current = self
            return self

        def __exit__(self, exc_type, exc, tb):
            type(self).current = type(self)._stack.pop()
            return False

    def _require_ctx():
        if _FakeContext.current is None:
            raise RuntimeError("No active MLIR Context")

    class _FakeLocation:
        def __init__(self, text="unknown"):
            self.text = text

        @classmethod
        def unknown(cls):
            return cls("unknown")

        @classmethod
        def file(cls, filename, line, col=0):
            return cls(f"{filename}:{line}:{col}")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class _FakeType:
        def __init__(self, text):
            self._text = text

        def __str__(self):
            return self._text

        def __repr__(self):
            return f"_FakeType({self._text!r})"

        def __eq__(self, other):
            return isinstance(other, _FakeType) and self._text == other._text

    class _FakeValue:
        def __init__(self, ty, name="%v"):
            self.type = ty
            self.name = name

    class _FakeBlock:
        def __init__(self, arg_types=()):
            self.arguments = [
                _FakeValue(t, f"%arg{i}") for i, t in enumerate(arg_types)
            ]
            self.operations = []

    class _FakeInsertionPoint:
        current = None
        _stack = []

        def __init__(self, block):
            self.block = block

        def __enter__(self):
            type(self)._stack.append(type(self).current)
            type(self).current = self.block
            return self

        def __exit__(self, exc_type, exc, tb):
            type(self).current = type(self)._stack.pop()
            return False

    class _FakeOp:
        def __init__(self, name, result_types=(), operands=(), attributes=None):
            self.name = name
            self.operation = self
            self.operands = list(operands)
            self.attributes = dict(attributes or {})
            self.results = [_FakeValue(t) for t in result_types]
            if _FakeInsertionPoint.current is not None:
                _FakeInsertionPoint.current.operations.append(self)

        @property
        def result(self):
            return self.results[0] if self.results else None

        def verify(self):
            return True

        @classmethod
        def create(cls, name, results=(), operands=(), attributes=None):
            return cls(
                name, result_types=results, operands=operands, attributes=attributes
            )

    class _FakeModule:
        def __init__(self):
            self.body = _FakeBlock()
            self.operation = self

        @classmethod
        def create(cls):
            _require_ctx()
            return cls()

        def verify(self):
            return True

        def __str__(self):
            funcs = [op.name for op in self.body.operations]
            return f"module {{ {', '.join(funcs)} }}"

    class _FakeIntegerType:
        @staticmethod
        def get_signless(bits):
            _require_ctx()
            return _FakeType(f"i{bits}")

        @staticmethod
        def get_unsigned(bits):
            _require_ctx()
            return _FakeType(f"ui{bits}")

        @staticmethod
        def get_signed(bits):
            _require_ctx()
            return _FakeType(f"si{bits}")

    class _FakeF16Type:
        @staticmethod
        def get():
            _require_ctx()
            return _FakeType("f16")

    class _FakeF32Type:
        @staticmethod
        def get():
            _require_ctx()
            return _FakeType("f32")

    class _FakeIndexType:
        @staticmethod
        def get():
            _require_ctx()
            return _FakeType("index")

    class _FakeMemRefType:
        @staticmethod
        def get(shape, elem):
            _require_ctx()
            dims = "x".join(str(d) for d in shape)
            return _FakeType(f"memref<{dims}x{elem}>")

    class _FakeAttribute:
        @staticmethod
        def parse(text):
            _require_ctx()
            return text

    class _FakeUnitAttr:
        @staticmethod
        def get(ctx=None):
            _require_ctx()
            return "unit"

    class _FakeFlatSymbolRefAttr:
        @staticmethod
        def get(sym):
            _require_ctx()
            return f"@{sym}"

    class _FakeBoolAttr:
        @staticmethod
        def get(val):
            _require_ctx()
            return bool(val)

    class _FakeShapedType:
        @staticmethod
        def get_dynamic_size():
            return -1

    class _FakeFunctionType:
        def __init__(self, inputs, results):
            self.inputs = list(inputs)
            self.results = list(results)

        @classmethod
        def get(cls, inputs, results):
            _require_ctx()
            return cls(inputs, results)

    class _FakeFuncOp(_FakeOp):
        def __init__(self, fn_name, fn_ty):
            super().__init__(f"func.func @{fn_name}")
            self.fn_name = fn_name
            self.fn_ty = fn_ty
            self._entry = None

        def add_entry_block(self):
            self._entry = _FakeBlock(self.fn_ty.inputs)
            return self._entry

    class _FakeReturnOp(_FakeOp):
        def __init__(self, operands=()):
            super().__init__("func.return", operands=operands)

    class _FakePtrType:
        @staticmethod
        def get(elem):
            _require_ctx()
            return _FakeType(f"!pto.ptr<{elem}>")

    class _FakeSetFFTsOp(_FakeOp):
        def __init__(self, ffts):
            super().__init__("pto.set_ffts", operands=[ffts])

    class _FakeEnum:
        NONE = 0
        ROUND = 1
        TRUNC = 2
        CEIL = 3
        FLOOR = 4
        RINT = 5
        CAST_RINT = 6
        ODD = 7
        INT8_SYM = 0
        INT8_ASYM = 1

    ir_mod.Attribute = _FakeAttribute
    ir_mod.BoolAttr = _FakeBoolAttr
    ir_mod.Context = _FakeContext
    ir_mod.F16Type = _FakeF16Type
    ir_mod.F32Type = _FakeF32Type
    ir_mod.FlatSymbolRefAttr = _FakeFlatSymbolRefAttr
    ir_mod.IndexType = _FakeIndexType
    ir_mod.InsertionPoint = _FakeInsertionPoint
    ir_mod.IntegerType = _FakeIntegerType
    ir_mod.Location = _FakeLocation
    ir_mod.MemRefType = _FakeMemRefType
    ir_mod.Module = _FakeModule
    ir_mod.Operation = _FakeOp
    ir_mod.ShapedType = _FakeShapedType
    ir_mod.UnitAttr = _FakeUnitAttr

    func_mod.FunctionType = _FakeFunctionType
    func_mod.FuncOp = _FakeFuncOp
    func_mod.ReturnOp = _FakeReturnOp

    pto_mod.register_dialect = lambda ctx, load=True: None
    pto_mod.PtrType = _FakePtrType
    pto_mod.SetFFTsOp = _FakeSetFFTsOp
    pto_mod.RoundMode = _FakeEnum
    pto_mod.QuantType = _FakeEnum

    dialects_mod.func = func_mod
    dialects_mod.arith = arith_mod
    dialects_mod.scf = scf_mod
    dialects_mod.pto = pto_mod
    mlir_mod.ir = ir_mod
    mlir_mod.dialects = dialects_mod

    sys.modules["mlir"] = mlir_mod
    sys.modules["mlir.ir"] = ir_mod
    sys.modules["mlir.dialects"] = dialects_mod
    sys.modules["mlir.dialects.func"] = func_mod
    sys.modules["mlir.dialects.arith"] = arith_mod
    sys.modules["mlir.dialects.scf"] = scf_mod
    sys.modules["mlir.dialects.pto"] = pto_mod
    return True


_ensure_mlir_available()

import importlib  # noqa: E402
from ptodsl import JitWrapper, jit, pto  # noqa: E402
from ptodsl.compiler import ir as ir_mod  # noqa: E402

jit_mod = importlib.import_module("ptodsl.compiler.jit")


class _FakeTypeStr:
    def __init__(self, text):
        self._text = text

    def __str__(self):
        return self._text


class _FakeCDLL:
    def __init__(self, path):
        self.path = path
        self.call_kernel = mock.MagicMock()


_GLOBAL_PTR_F32 = pto.PtrType(pto.float32)
_GLOBAL_I32 = pto.int32


class TestJitWrapperBuildAndAbi(unittest.TestCase):
    def test_ir_all_exports_exist(self):
        for symbol in ir_mod.__all__:
            self.assertTrue(
                hasattr(ir_mod, symbol),
                f"ptodsl.compiler.ir.__all__ exports missing symbol {symbol!r}",
            )
        self.assertTrue(callable(ir_mod.get_last_entry_meta))

    def test_build_single_kernel_populates_arg_types_and_caller(self):
        @jit(block_dim=4)
        def simple_kernel(arg0: "_GLOBAL_PTR_F32", n: "_GLOBAL_I32") -> None:
            return None

        with tempfile.TemporaryDirectory() as tmp:
            simple_kernel._output_dir = Path(tmp)
            simple_kernel._lib_path = Path(tmp) / "kernel.so"
            fake_lib = _FakeCDLL(str(simple_kernel._lib_path))

            with (
                mock.patch.object(jit_mod.subprocess, "run") as mock_run,
                mock.patch.object(
                    simple_kernel, "_compile_shared_library"
                ) as mock_compile,
                mock.patch.object(jit_mod.ctypes, "CDLL", return_value=fake_lib),
            ):
                simple_kernel._build()

            self.assertTrue(simple_kernel._compiled)
            self.assertEqual(simple_kernel._arg_types, ["!pto.ptr<f32>", "i32"])
            self.assertEqual(
                fake_lib.call_kernel.argtypes,
                [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32],
            )
            mock_run.assert_called_once()
            mock_compile.assert_called_once()

            caller_cpp = (Path(tmp) / "caller.cpp").read_text(encoding="utf-8")
            self.assertIn(
                'extern "C" void call_kernel(uint32_t blockDim, void *stream, '
                "uint8_t *arg0, int32_t n)",
                caller_cpp,
            )
            self.assertIn(
                "simple_kernel<<<blockDim, nullptr, stream>>>((float *)arg0, n);",
                caller_cpp,
            )

    def test_build_module_mode_forwards_flag_and_uses_entry_meta(self):
        @jit(block_dim=2, module=True, init_ffts="ffts_addr")
        def my_module_builder():
            @pto.func(kernel="vector")
            def worker(x: "_GLOBAL_PTR_F32") -> None:
                return None

            @pto.func
            def launch_entry(
                ffts_addr: jit_mod._LazyType(jit_mod._make_ffts_type, (), {}),
                x: "_GLOBAL_PTR_F32",
                n: "_GLOBAL_I32",
            ) -> None:
                pto.set_ffts(ffts_addr)
                pto.call(worker, x)

        with tempfile.TemporaryDirectory() as tmp:
            my_module_builder._output_dir = Path(tmp)
            my_module_builder._lib_path = Path(tmp) / "kernel.so"
            fake_lib = _FakeCDLL(str(my_module_builder._lib_path))

            with (
                mock.patch.object(jit_mod.subprocess, "run"),
                mock.patch.object(my_module_builder, "_compile_shared_library"),
                mock.patch.object(jit_mod.ctypes, "CDLL", return_value=fake_lib),
            ):
                my_module_builder._build()

            self.assertEqual(my_module_builder._entry_name, "launch_entry")
            self.assertEqual(
                list(my_module_builder._sig.parameters.keys()),
                ["ffts_addr", "x", "n"],
            )
            self.assertEqual(
                my_module_builder._arg_types,
                ["memref<256xui64>", "!pto.ptr<f32>", "i32"],
            )
            self.assertEqual(
                fake_lib.call_kernel.argtypes,
                [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32],
            )
            caller_cpp = (Path(tmp) / "caller.cpp").read_text(encoding="utf-8")
            self.assertIn("rtGetC2cCtrlAddr", caller_cpp)
            self.assertIn(
                'extern "C" void call_kernel(uint32_t blockDim, void *stream, '
                "uint8_t *x, int32_t n)",
                caller_cpp,
            )
            self.assertIn(
                "launch_entry<<<blockDim, nullptr, stream>>>("
                "reinterpret_cast<uint64_t *>(fftsAddr), (float *)x, n);",
                caller_cpp,
            )

    def test_build_module_mode_without_entry_raises(self):
        @jit(block_dim=1, module=True)
        def empty_module():
            @pto.func(kernel="vector")
            def worker(x: "_GLOBAL_PTR_F32") -> None:
                return None

        with tempfile.TemporaryDirectory() as tmp:
            empty_module._output_dir = Path(tmp)
            empty_module._lib_path = Path(tmp) / "kernel.so"
            with self.assertRaisesRegex(RuntimeError, "entry function"):
                empty_module._build()

    def test_init_ffts_single_kernel_preserves_globals_and_resolves_ffts_param(self):
        captured_ptr_type = pto.PtrType(pto.float32)

        @jit(block_dim=3, init_ffts="ffts_addr")
        def ffts_kernel(
            x: "_GLOBAL_PTR_F32",
            y: captured_ptr_type,
            count: "_GLOBAL_I32" = 8,
        ) -> None:
            _ = captured_ptr_type
            return None

        # Verify source file points to this test file rather than jit.py
        self.assertEqual(
            Path(inspect.getsourcefile(inspect.unwrap(ffts_kernel._fn))).resolve(),
            Path(__file__).resolve(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            ffts_kernel._output_dir = Path(tmp)
            ffts_kernel._lib_path = Path(tmp) / "kernel.so"
            fake_lib = _FakeCDLL(str(ffts_kernel._lib_path))

            with (
                mock.patch.object(jit_mod.subprocess, "run"),
                mock.patch.object(ffts_kernel, "_compile_shared_library"),
                mock.patch.object(jit_mod.ctypes, "CDLL", return_value=fake_lib),
            ):
                ffts_kernel._build()

            self.assertEqual(
                ffts_kernel._arg_types,
                ["!pto.ptr<f32>", "!pto.ptr<f32>", "i32", "memref<256xui64>"],
            )
            self.assertEqual(
                fake_lib.call_kernel.argtypes,
                [
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ],
            )
            caller_cpp = (Path(tmp) / "caller.cpp").read_text(encoding="utf-8")
            self.assertIn(
                "ffts_kernel<<<blockDim, nullptr, stream>>>((float *)x, (float *)y, "
                "count, reinterpret_cast<uint64_t *>(fftsAddr));",
                caller_cpp,
            )
            # Default count=8 should be filled and ffts_addr excluded
            prepared = ffts_kernel._prepare_call_args((0x1000, 0x2000))
            self.assertEqual(len(prepared), 3)
            self.assertEqual(prepared[0].value, 0x1000)
            self.assertEqual(prepared[1].value, 0x2000)
            self.assertEqual(prepared[2], 8)

    def test_bf16_pointer_not_shadowed_by_f16(self):
        self.assertEqual(
            jit_mod._ptr_elem_cpp_type(_FakeTypeStr("!pto.ptr<bf16>")), "bfloat16_t"
        )
        self.assertEqual(
            jit_mod._ptr_elem_cpp_type(_FakeTypeStr("!pto.ptr<f16>")), "__fp16"
        )
        self.assertEqual(
            jit_mod._ptr_elem_cpp_type(_FakeTypeStr("!pto.ptr<f32>")), "float"
        )

        def mixed_half_kernel(a: "ptr_bf16", b: "ptr_f16") -> None:
            return None

        wrapper = JitWrapper(mixed_half_kernel, block_dim=1)
        wrapper._arg_types = [
            _FakeTypeStr("!pto.ptr<bf16>"),
            _FakeTypeStr("!pto.ptr<f16>"),
        ]
        caller_cpp = wrapper._generate_caller_cpp("kernel.cpp")
        self.assertIn(
            "mixed_half_kernel<<<blockDim, nullptr, stream>>>("
            "(bfloat16_t *)a, (__fp16 *)b);",
            caller_cpp,
        )

    def test_f16_and_bf16_scalar_abi_uses_float_and_casts_at_launch(self):
        self.assertEqual(jit_mod._scalar_cpp_type(_FakeTypeStr("f16")), "float")
        self.assertIs(jit_mod._scalar_ctype(_FakeTypeStr("f16")), ctypes.c_float)
        self.assertEqual(jit_mod._scalar_cpp_type(_FakeTypeStr("bf16")), "float")
        self.assertIs(jit_mod._scalar_ctype(_FakeTypeStr("bf16")), ctypes.c_float)

        def scale_kernel(x: "ptr_f16", alpha: "f16", beta: "bf16") -> None:
            return None

        wrapper = JitWrapper(scale_kernel, block_dim=1)
        wrapper._arg_types = [
            _FakeTypeStr("!pto.ptr<f16>"),
            _FakeTypeStr("f16"),
            _FakeTypeStr("bf16"),
        ]
        caller_cpp = wrapper._generate_caller_cpp("kernel.cpp")
        self.assertIn(
            'extern "C" void call_kernel(uint32_t blockDim, void *stream, '
            "uint8_t *x, float alpha, float beta)",
            caller_cpp,
        )
        self.assertIn(
            "scale_kernel<<<blockDim, nullptr, stream>>>((__fp16 *)x, "
            "static_cast<__fp16>(alpha), static_cast<bfloat16_t>(beta));",
            caller_cpp,
        )

    def test_prepare_call_args_rejects_missing_required_scalar(self):
        def scalar_kernel(x: "ptr_f32", n: "i32", stride: "i32" = 1) -> None:
            return None

        wrapper = JitWrapper(scalar_kernel, block_dim=1)
        wrapper._arg_types = [
            _FakeTypeStr("!pto.ptr<f32>"),
            _FakeTypeStr("i32"),
            _FakeTypeStr("i32"),
        ]

        with self.assertRaisesRegex(TypeError, "Missing required pointer argument 'x'"):
            wrapper._prepare_call_args(())

        with self.assertRaisesRegex(TypeError, "Missing required scalar argument 'n'"):
            wrapper._prepare_call_args((0x1000,))

        # Providing required pointer + scalar succeeds and fills default stride=1
        args = wrapper._prepare_call_args((0x1000, 64))
        self.assertEqual(args[0].value, 0x1000)
        self.assertEqual(args[1], 64)
        self.assertEqual(args[2], 1)

        with self.assertRaisesRegex(TypeError, "Expected at most 3 arguments"):
            wrapper._prepare_call_args((0x1000, 64, 2, 99))


if __name__ == "__main__":
    unittest.main()
