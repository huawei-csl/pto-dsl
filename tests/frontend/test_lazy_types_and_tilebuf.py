"""Unit tests for lazy context types, closure _LazyType resolution,
and TileBufConfig cross-context safety.
"""

import contextlib
import sys
import types
import unittest
from unittest import mock


def _ensure_mlir_available():
    """Install a minimal fake ``mlir`` package with strict Context-ownership checks
    only when real MLIR is absent.
    """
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
        ctx = _FakeContext.current
        if ctx is None:
            raise RuntimeError("No active MLIR Context")
        return ctx

    def _assert_same_ctx(obj, label):
        ctx = _require_ctx()
        owner = getattr(obj, "_ctx", None)
        if owner is not None and owner is not ctx:
            raise RuntimeError(
                f"Cross-context MLIR object use for {label}: "
                f"created in {owner!r}, used in {ctx!r}"
            )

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
        def __init__(self, text, ctx=None):
            self._text = text
            self._ctx = ctx

        def __str__(self):
            return self._text

        def __repr__(self):
            return f"_FakeType({self._text!r})"

    class _FakeAttr:
        def __init__(self, text, ctx):
            self._text = text
            self._ctx = ctx

        def __str__(self):
            return self._text

        def __repr__(self):
            return f"_FakeAttr({self._text!r})"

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
            funcs = []
            for op in self.body.operations:
                if hasattr(op, "fn_ty"):
                    inputs = ", ".join(str(t) for t in op.fn_ty.inputs)
                    funcs.append(f"{op.name}({inputs})")
                else:
                    funcs.append(op.name)
            return f"module {{ {', '.join(funcs)} }}"

    class _FakeIntegerType:
        @staticmethod
        def get_signless(bits):
            return _FakeType(f"i{bits}", _require_ctx())

        @staticmethod
        def get_unsigned(bits):
            return _FakeType(f"ui{bits}", _require_ctx())

        @staticmethod
        def get_signed(bits):
            return _FakeType(f"si{bits}", _require_ctx())

    class _FakeF16Type:
        @staticmethod
        def get():
            return _FakeType("f16", _require_ctx())

    class _FakeF32Type:
        @staticmethod
        def get():
            return _FakeType("f32", _require_ctx())

    class _FakeIndexType:
        @staticmethod
        def get():
            return _FakeType("index", _require_ctx())

    class _FakeMemRefType:
        @staticmethod
        def get(shape, elem):
            ctx = _require_ctx()
            _assert_same_ctx(elem, "MemRefType.elem")
            dims = "x".join(str(d) for d in shape)
            return _FakeType(f"memref<{dims}x{elem}>", ctx)

    class _FakeAttribute:
        @staticmethod
        def parse(text):
            return _FakeAttr(text, _require_ctx())

    class _FakeUnitAttr:
        @staticmethod
        def get(ctx=None):
            return _FakeAttr("unit", _require_ctx())

    class _FakeFlatSymbolRefAttr:
        @staticmethod
        def get(sym):
            return _FakeAttr(f"@{sym}", _require_ctx())

    class _FakeBoolAttr:
        @staticmethod
        def get(val):
            return _FakeAttr(str(bool(val)), _require_ctx())

    class _FakeShapedType:
        @staticmethod
        def get_dynamic_size():
            return -1

    class _FakeFunctionType:
        def __init__(self, inputs, results):
            for t in list(inputs) + list(results):
                _assert_same_ctx(t, "FunctionType")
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

    class _FakeConstantOp(_FakeOp):
        def __init__(self, ty, value):
            _assert_same_ctx(ty, "ConstantOp.type")
            if not isinstance(ty, _FakeType):
                raise TypeError(f"Expected MLIR type, got {type(ty)!r}")
            super().__init__(
                "arith.constant", result_types=[ty], attributes={"value": value}
            )

    class _FakeIndexCastOp(_FakeOp):
        def __init__(self, dst_ty, val):
            _assert_same_ctx(dst_ty, "IndexCastOp.type")
            if not isinstance(dst_ty, _FakeType):
                raise TypeError(f"Expected MLIR type, got {type(dst_ty)!r}")
            super().__init__("arith.index_cast", result_types=[dst_ty], operands=[val])

    class _FakeTruncFOp(_FakeOp):
        def __init__(self, dst_ty, val):
            _assert_same_ctx(dst_ty, "TruncFOp.type")
            if not isinstance(dst_ty, _FakeType):
                raise TypeError(f"Expected MLIR type, got {type(dst_ty)!r}")
            super().__init__("arith.truncf", result_types=[dst_ty], operands=[val])

    class _FakePIPE:
        PIPE_ALL = "PIPE_ALL"
        PIPE_FIX = "PIPE_FIX"
        PIPE_MTE3 = "PIPE_MTE3"

    class _FakeBLayout:
        RowMajor = "row_major"
        ColMajor = "col_major"

    class _FakeSLayout:
        NoneBox = "none_box"
        RowMajor = "row_major"
        ColMajor = "col_major"

    class _FakePadValue:
        Null = "null"

    class _FakeAddressSpace:
        VEC = "vec"
        MAT = "mat"
        LEFT = "left"
        RIGHT = "right"
        ACC = "acc"
        BIAS = "bias"

    class _FakeTileConfig:
        fractalABSize = 512
        fractalCSize = 1024

    class _FakePipeAttr:
        @staticmethod
        def get(pipe_enum):
            return _FakeAttr(f"#pto.pipe<{pipe_enum}>", _require_ctx())

    class _FakeBLayoutAttr:
        @staticmethod
        def get(val):
            return _FakeAttr(f"#pto.blayout<{val}>", _require_ctx())

    class _FakeSLayoutAttr:
        @staticmethod
        def get(val):
            return _FakeAttr(f"#pto.slayout<{val}>", _require_ctx())

    class _FakePadValueAttr:
        @staticmethod
        def get(val):
            return _FakeAttr(f"#pto.pad<{val}>", _require_ctx())

    class _FakeAddressSpaceAttr:
        @staticmethod
        def get(val):
            return _FakeAttr(f"#pto.addr<{val}>", _require_ctx())

    class _FakeTileBufConfigAttr:
        @staticmethod
        def get(bl, sl, s_fractal_size, pd):
            ctx = _require_ctx()
            _assert_same_ctx(bl, "TileBufConfigAttr.bl")
            _assert_same_ctx(sl, "TileBufConfigAttr.sl")
            _assert_same_ctx(pd, "TileBufConfigAttr.pd")
            return _FakeAttr(f"#pto.cfg<{bl},{sl},{s_fractal_size},{pd}>", ctx)

    class _FakePtrType:
        @staticmethod
        def get(elem):
            ctx = _require_ctx()
            _assert_same_ctx(elem, "PtrType.elem")
            return _FakeType(f"!pto.ptr<{elem}>", ctx)

    class _FakeTensorViewType:
        @staticmethod
        def get(rank_or_shape, elem):
            ctx = _require_ctx()
            _assert_same_ctx(elem, "TensorViewType.elem")
            return _FakeType(f"!pto.tensor_view<{rank_or_shape},{elem}>", ctx)

    class _FakeTileBufType:
        @staticmethod
        def get(shape, dtype, space, valid_shape, cfg):
            ctx = _require_ctx()
            _assert_same_ctx(dtype, "TileBufType.dtype")
            _assert_same_ctx(space, "TileBufType.space")
            _assert_same_ctx(cfg, "TileBufType.cfg")
            return _FakeType(f"!pto.tile_buf<{shape},{dtype},{space},{cfg}>", ctx)

    def _expect_mlir_type(ty, op_name):
        _assert_same_ctx(ty, op_name)
        if not isinstance(ty, _FakeType):
            raise TypeError(f"{op_name} expected MLIR type, got {type(ty)!r}")

    def _expect_mlir_attr(attr, op_name):
        _assert_same_ctx(attr, op_name)
        if not isinstance(attr, _FakeAttr):
            raise TypeError(f"{op_name} expected MLIR attr, got {type(attr)!r}")

    class _FakeAllocTileOp(_FakeOp):
        def __init__(self, tile_type, **kwargs):
            _expect_mlir_type(tile_type, "AllocTileOp")
            super().__init__(
                "pto.alloc_tile", result_types=[tile_type], attributes=kwargs
            )

    class _FakeDeclareGlobalOp(_FakeOp):
        def __init__(self, tensor_type):
            _expect_mlir_type(tensor_type, "DeclareGlobalOp")
            super().__init__("pto.declare_global", result_types=[tensor_type])

    class _FakeTPopOp(_FakeOp):
        def __init__(self, dest, pipe_handle, split):
            super().__init__(
                "pto.tpop", operands=[dest, pipe_handle], attributes={"split": split}
            )

    class _FakeTPopFromAicOp(_FakeOp):
        def __init__(self, tile_type, split, id=None):
            _expect_mlir_type(tile_type, "TPopFromAicOp")
            super().__init__(
                "pto.tpop_from_aic",
                result_types=[tile_type],
                attributes={"split": split, "id": id},
            )

    class _FakeTPopFromAivOp(_FakeOp):
        def __init__(self, tile_type, split, id=None):
            _expect_mlir_type(tile_type, "TPopFromAivOp")
            super().__init__(
                "pto.tpop_from_aiv",
                result_types=[tile_type],
                attributes={"split": split, "id": id},
            )

    class _FakeTReshapeOp(_FakeOp):
        def __init__(self, dst_type, src):
            _expect_mlir_type(dst_type, "TReshapeOp")
            super().__init__("pto.treshape", result_types=[dst_type], operands=[src])

    class _FakeSetFFTsOp(_FakeOp):
        def __init__(self, ffts):
            super().__init__("pto.set_ffts", operands=[ffts])

    def _fake_load_scalar(result_type, ptr, offset):
        _expect_mlir_type(result_type, "load_scalar")
        return _FakeOp(
            "pto.load_scalar", result_types=[result_type], operands=[ptr, offset]
        ).result

    def _fake_tgetval(dtype, src, offset):
        _expect_mlir_type(dtype, "tgetval")
        return _FakeOp(
            "pto.tgetval", result_types=[dtype], operands=[src, offset]
        ).result

    def _fake_sync_set(pipe, event_id, ffts_mode):
        _expect_mlir_attr(pipe, "sync_set")
        return _FakeOp(
            "pto.sync_set",
            attributes={"pipe": pipe, "event_id": event_id, "ffts_mode": ffts_mode},
        )

    def _fake_sync_wait(pipe, event_id):
        _expect_mlir_attr(pipe, "sync_wait")
        return _FakeOp("pto.sync_wait", attributes={"pipe": pipe, "event_id": event_id})

    def _fake_barrier(sync_op):
        _expect_mlir_attr(sync_op, "barrier")
        return _FakeOp("pto.barrier", attributes={"sync_op": sync_op})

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
    ir_mod.Type = _FakeType
    ir_mod.UnitAttr = _FakeUnitAttr

    func_mod.FunctionType = _FakeFunctionType
    func_mod.FuncOp = _FakeFuncOp
    func_mod.ReturnOp = _FakeReturnOp

    arith_mod.ConstantOp = _FakeConstantOp
    arith_mod.IndexCastOp = _FakeIndexCastOp
    arith_mod.TruncFOp = _FakeTruncFOp

    pto_mod.register_dialect = lambda ctx, load=True: None
    pto_mod.PIPE = _FakePIPE
    pto_mod.PipeAttr = _FakePipeAttr
    pto_mod.BLayout = _FakeBLayout
    pto_mod.BLayoutAttr = _FakeBLayoutAttr
    pto_mod.SLayout = _FakeSLayout
    pto_mod.SLayoutAttr = _FakeSLayoutAttr
    pto_mod.PadValue = _FakePadValue
    pto_mod.PadValueAttr = _FakePadValueAttr
    pto_mod.AddressSpace = _FakeAddressSpace
    pto_mod.AddressSpaceAttr = _FakeAddressSpaceAttr
    pto_mod.TileConfig = _FakeTileConfig
    pto_mod.TileBufConfigAttr = _FakeTileBufConfigAttr
    pto_mod.PtrType = _FakePtrType
    pto_mod.TensorViewType = _FakeTensorViewType
    pto_mod.TileBufType = _FakeTileBufType
    pto_mod.AllocTileOp = _FakeAllocTileOp
    pto_mod.DeclareGlobalOp = _FakeDeclareGlobalOp
    pto_mod.TPopOp = _FakeTPopOp
    pto_mod.TPopFromAicOp = _FakeTPopFromAicOp
    pto_mod.TPopFromAivOp = _FakeTPopFromAivOp
    pto_mod.TReshapeOp = _FakeTReshapeOp
    pto_mod.SetFFTsOp = _FakeSetFFTsOp
    pto_mod.load_scalar = _fake_load_scalar
    pto_mod.tgetval = _fake_tgetval
    pto_mod.sync_set = _fake_sync_set
    pto_mod.sync_wait = _fake_sync_wait
    pto_mod.barrier = _fake_barrier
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

from mlir.dialects import arith as _arith, pto as _pto  # noqa: E402
from mlir.ir import Context, Location  # noqa: E402
from ptodsl import pto, scalar as s, tile, to_ir_module  # noqa: E402
from ptodsl.api.type_def import TileBufConfig, _LazyType  # noqa: E402

_EXISTING_NONE_GLOBAL = None
_MODULE_PTR_TYPE = pto.PtrType(pto.float32)


def _top_level_kernel(arg0: "_MODULE_PTR_TYPE") -> None:
    return None


class TestLazyContextTypesAndTileBufCache(unittest.TestCase):
    def test_ffts_type_and_pipe_attrs_are_lazy_outside_context(self):
        lazy_ffts = pto.ffts_type
        lazy_pipe_all = pto.PIPE_ALL
        lazy_pipe_fix = pto.PIPE_FIX

        self.assertIsInstance(lazy_ffts, _LazyType)
        self.assertIsInstance(lazy_pipe_all, _LazyType)
        self.assertIsInstance(lazy_pipe_fix, _LazyType)

        with self.assertRaises(AttributeError):
            _ = pto.PIPE_NONEXISTENT_XYZ

        with Context() as ctx, Location.unknown():
            _pto.register_dialect(ctx, load=True)
            mat_ffts = pto.ffts_type
            mat_pipe = pto.PIPE_ALL
            self.assertNotIsInstance(mat_ffts, _LazyType)
            self.assertNotIsInstance(mat_pipe, _LazyType)
            self.assertEqual(str(mat_ffts), "memref<256xui64>")
            self.assertEqual(str(lazy_ffts.materialize()), "memref<256xui64>")

        # Verify lazy PIPE_* values materialize cleanly inside a full MLIR kernel
        pipe_box = {"all": lazy_pipe_all, "fix": lazy_pipe_fix}

        @to_ir_module
        def sync_pipe_kernel(arg0: "_MODULE_PTR_TYPE") -> None:
            pto.sync_set(pipe_box["fix"], 0)
            pto.sync_wait(pipe_box["fix"], 0)
            pto.barrier(pipe_box["all"])

        self.assertIn("sync_pipe_kernel", str(sync_pipe_kernel))

    def test_string_annotations_resolve_enclosing_builder_locals(self):
        def build():
            dtype = pto.float32
            ptr_type = pto.PtrType(dtype)
            index_dtype = pto.int32

            @to_ir_module
            def closure_annot_kernel(
                arg0: "ptr_type",
                argN: "index_dtype",
            ) -> None:
                # ptr_type and index_dtype are not referenced in the body,
                # so they are absent from closure_annot_kernel.__closure__.
                _ = s.index_cast(argN)

            return closure_annot_kernel

        ir_mod = build()
        self.assertIn("closure_annot_kernel", str(ir_mod))

    def test_sibling_caller_local_does_not_shadow_module_global(self):
        # A local with the same name as a module global in a sibling caller must
        # NOT leak into a top-level kernel compiled via to_ir_module(...).
        def sibling_caller():
            _MODULE_PTR_TYPE = pto.PtrType(pto.float16)
            _ = _MODULE_PTR_TYPE
            return to_ir_module(_top_level_kernel)

        ir_mod = sibling_caller()
        ir_text = str(ir_mod)
        self.assertIn("!pto.ptr<f32>", ir_text)
        self.assertNotIn("!pto.ptr<f16>", ir_text)

    def test_non_type_enclosing_local_does_not_clobber_global_annotation(self):
        def build():
            # Ordinary non-type local sharing a name with a module global _LazyType
            _MODULE_PTR_TYPE = 12345
            _ = _MODULE_PTR_TYPE

            @to_ir_module
            def kernel_with_shadow_int(arg0: "_MODULE_PTR_TYPE") -> None:
                return None

            return kernel_with_shadow_int

        ir_mod = build()
        self.assertIn("!pto.ptr<f32>", str(ir_mod))

    def test_restore_globals_preserves_none_and_reuses_closure_types(self):
        def build_two():
            dtype = pto.float32
            _EXISTING_NONE_GLOBAL = pto.PtrType(dtype)
            tile_type = pto.TileBufType(shape=[1, 32], dtype=dtype, memory_space="VEC")

            @to_ir_module
            def kernel_a(arg0: "_EXISTING_NONE_GLOBAL") -> None:
                _ = pto.alloc_tile(tile_type)

            # Closure cell must be restored to _LazyType so kernel_b
            # materializes fresh types in its own Context (no cross-context reuse).
            self.assertIsInstance(tile_type, _LazyType)

            @to_ir_module
            def kernel_b(arg0: "_EXISTING_NONE_GLOBAL") -> None:
                _ = pto.alloc_tile(tile_type)

            return kernel_a, kernel_b

        ka, kb = build_two()
        self.assertIn("kernel_a", str(ka))
        self.assertIn("kernel_b", str(kb))
        self.assertIn("_EXISTING_NONE_GLOBAL", globals())
        self.assertIsNone(globals()["_EXISTING_NONE_GLOBAL"])

    def test_module_mode_inner_func_resolves_local_and_enclosing_types(self):
        def build_mod():
            outer_ffts = pto.ffts_type
            outer_ptr = pto.PtrType(pto.float32)

            @to_ir_module(module=True)
            def mod_builder():
                local_i32 = pto.int32

                @pto.func(kernel="vector")
                def worker(x: "outer_ptr", n: "local_i32") -> None:
                    return None

                @pto.func
                def entry(ffts: "outer_ffts", x: "outer_ptr", n: "local_i32") -> None:
                    pto.set_ffts(ffts)
                    pto.call(worker, x, n)

            return mod_builder

        ir_mod = build_mod()
        self.assertIn("worker", str(ir_mod))
        self.assertIn("entry", str(ir_mod))

    def test_all_api_wrappers_materialize_lazy_type_arguments(self):
        lazy_f32 = pto.float32
        lazy_f16 = pto.float16
        lazy_i32 = pto.int32
        lazy_tensor = pto.TensorType(rank=2, dtype=lazy_f32)
        lazy_tile = pto.TileBufType(shape=[1, 32], dtype=lazy_f32, memory_space="VEC")
        lazy_pipe = pto.PIPE_ALL

        seen = {}
        dummy_val = object()

        def _capture_result(key):
            def _fn(first_arg, *args, **kwargs):
                seen[key] = first_arg
                return types.SimpleNamespace(result=dummy_val)

            return _fn

        def _capture_direct(key):
            def _fn(first_arg, *args, **kwargs):
                seen[key] = first_arg
                return dummy_val

            return _fn

        with Context() as ctx, Location.unknown():
            _pto.register_dialect(ctx, load=True)
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    mock.patch.object(
                        _arith, "ConstantOp", side_effect=_capture_result("const")
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _arith,
                        "IndexCastOp",
                        side_effect=_capture_result("index_cast"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _arith, "TruncFOp", side_effect=_capture_result("truncf")
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto,
                        "DeclareGlobalOp",
                        side_effect=_capture_result("declare_global"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto,
                        "load_scalar",
                        side_effect=_capture_direct("load_scalar"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto, "AllocTileOp", side_effect=_capture_result("tpop")
                    )
                )
                stack.enter_context(mock.patch.object(_pto, "TPopOp"))
                stack.enter_context(
                    mock.patch.object(
                        _pto,
                        "TPopFromAicOp",
                        side_effect=_capture_result("tpop_from_aic"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto,
                        "TPopFromAivOp",
                        side_effect=_capture_result("tpop_from_aiv"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto, "TReshapeOp", side_effect=_capture_result("reshape")
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto, "tgetval", side_effect=_capture_direct("getval")
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto, "sync_set", side_effect=_capture_direct("sync_set")
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto, "sync_wait", side_effect=_capture_direct("sync_wait")
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        _pto, "barrier", side_effect=_capture_direct("barrier")
                    )
                )

                s.const(0.0, lazy_f32)
                s.index_cast(dummy_val, lazy_i32)
                s.truncf(dummy_val, lazy_f16)
                pto.declare_global(lazy_tensor)
                pto.load_scalar(lazy_f32, dummy_val, dummy_val)
                pto.tpop(lazy_tile, dummy_val, 0)
                pto.tpop_from_aic(lazy_tile, 0)
                pto.tpop_from_aiv(lazy_tile, 0)
                tile.reshape(lazy_tile, dummy_val)
                tile.getval(dummy_val, dummy_val, dtype=lazy_f32)
                pto.sync_set(lazy_pipe, 0)
                pto.sync_wait(lazy_pipe, 0)
                pto.barrier(lazy_pipe)

            expected_keys = {
                "const",
                "index_cast",
                "truncf",
                "declare_global",
                "load_scalar",
                "tpop",
                "tpop_from_aic",
                "tpop_from_aiv",
                "reshape",
                "getval",
                "sync_set",
                "sync_wait",
                "barrier",
            }
            self.assertEqual(set(seen.keys()), expected_keys)
            for key, materialized in seen.items():
                self.assertNotIsInstance(
                    materialized,
                    _LazyType,
                    f"{key} received an unmaterialized _LazyType",
                )
            self.assertEqual(str(seen["const"]), "f32")
            self.assertEqual(str(seen["index_cast"]), "i32")
            self.assertEqual(str(seen["truncf"]), "f16")
            self.assertIn("tile_buf", str(seen["tpop"]))
            self.assertIn("tile_buf", str(seen["tpop_from_aic"]))
            self.assertIn("tile_buf", str(seen["tpop_from_aiv"]))
            self.assertIn("tile_buf", str(seen["reshape"]))
            self.assertEqual(str(seen["getval"]), "f32")
            self.assertEqual(str(seen["load_scalar"]), "f32")
            self.assertIn("pipe", str(seen["barrier"]).lower())

    def test_tilebuf_config_safe_across_multiple_contexts(self):
        # Case 1: created inside ctx1, reused inside ctx2
        with Context() as ctx1, Location.unknown():
            _pto.register_dialect(ctx1, load=True)
            cfg_in_ctx = TileBufConfig(blayout="ColMajor", slayout="RowMajor")
            attr1_str = str(cfg_in_ctx.attr).lower()
            self.assertTrue("col_major" in attr1_str or "colmajor" in attr1_str)

        with Context() as ctx2, Location.unknown():
            _pto.register_dialect(ctx2, load=True)
            attr2_str = str(cfg_in_ctx.attr).lower()
            self.assertTrue("col_major" in attr2_str or "colmajor" in attr2_str)

        # Case 2: created outside any Context, reused across two @to_ir_module builds
        shared_cfg = TileBufConfig()
        shared_tile = pto.TileBufType(
            shape=[1, 32], dtype=pto.float16, memory_space="VEC", config=shared_cfg
        )
        ptr_f16 = pto.PtrType(pto.float16)

        @to_ir_module
        def first_kernel(x: "ptr_f16") -> None:
            _ = pto.alloc_tile(shared_tile)

        @to_ir_module
        def second_kernel(x: "ptr_f16") -> None:
            _ = pto.alloc_tile(shared_tile)

        self.assertIn("first_kernel", str(first_kernel))
        self.assertIn("second_kernel", str(second_kernel))


if __name__ == "__main__":
    unittest.main()
