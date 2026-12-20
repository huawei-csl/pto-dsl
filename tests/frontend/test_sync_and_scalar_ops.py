"""Unit tests for synchronization event handling and scalar float/integer ops."""

import ast
import contextlib
import pathlib
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCALAR_PATH = REPO_ROOT / "ptodsl/api/scalar.py"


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

    class _FakeLocation:
        @classmethod
        def unknown(cls):
            return cls()

        @classmethod
        def file(cls, filename, line, col=0):
            return cls()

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

    class _FakeValue:
        def __init__(self, ty, op_name=None, operands=(), predicate=None):
            self.type = ty
            self.op_name = op_name
            self.operands = operands
            self.predicate = predicate

    class _FakeIntegerType:
        @staticmethod
        def get_signless(bits):
            return _FakeType(f"i{bits}")

        @staticmethod
        def get_unsigned(bits):
            return _FakeType(f"ui{bits}")

        @staticmethod
        def get_signed(bits):
            return _FakeType(f"si{bits}")

    class _FakeF16Type:
        @staticmethod
        def get():
            return _FakeType("f16")

        @staticmethod
        def isinstance(ty):
            # Mirror nanobind MLIR behavior: non-Type objects raise TypeError.
            if not isinstance(ty, _FakeType):
                raise TypeError("incompatible function arguments")
            return str(ty) == "f16"

    class _FakeF32Type:
        @staticmethod
        def get():
            return _FakeType("f32")

        @staticmethod
        def isinstance(ty):
            if not isinstance(ty, _FakeType):
                raise TypeError("incompatible function arguments")
            return str(ty) == "f32"

    class _FakeIndexType:
        @staticmethod
        def get():
            return _FakeType("index")

    class _FakeBinOp:
        _op_name = ""

        def __init__(self, lhs, rhs):
            self.result = _FakeValue(
                lhs.type, op_name=self._op_name, operands=(lhs, rhs)
            )

    def _make_binop(name):
        return type(name, (_FakeBinOp,), {"_op_name": name})

    class _FakeCmpOp:
        _op_name = ""

        def __init__(self, predicate, lhs, rhs):
            self.result = _FakeValue(
                _FakeType("i1"),
                op_name=self._op_name,
                operands=(lhs, rhs),
                predicate=predicate,
            )

    class _FakeCmpIOp(_FakeCmpOp):
        _op_name = "CmpIOp"

    class _FakeCmpFOp(_FakeCmpOp):
        _op_name = "CmpFOp"

    class _FakeCmpIPredicate:
        slt = "slt"
        sgt = "sgt"
        sle = "sle"
        sge = "sge"
        eq = "eq"
        ne = "ne"

    class _FakeCmpFPredicate:
        OLT = "OLT"
        OGT = "OGT"
        OLE = "OLE"
        OGE = "OGE"
        OEQ = "OEQ"
        UNE = "UNE"

    class _FakeEventAttr:
        def __init__(self, eid):
            self.eid = eid

        def __repr__(self):
            return f"EVENT_ID{self.eid}"

    class _FakePIPE:
        PIPE_ALL = "PIPE_ALL"

    class _FakePipeAttr:
        @staticmethod
        def get(val):
            return f"#pto.pipe<{val}>"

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

    ir_mod.Attribute = object
    ir_mod.BoolAttr = object
    ir_mod.Context = _FakeContext
    ir_mod.F16Type = _FakeF16Type
    ir_mod.F32Type = _FakeF32Type
    ir_mod.FlatSymbolRefAttr = object
    ir_mod.IndexType = _FakeIndexType
    ir_mod.InsertionPoint = object
    ir_mod.IntegerType = _FakeIntegerType
    ir_mod.Location = _FakeLocation
    ir_mod.MemRefType = object
    ir_mod.Module = object
    ir_mod.Operation = object
    ir_mod.ShapedType = object
    ir_mod.UnitAttr = object

    arith_mod.AddIOp = _make_binop("AddIOp")
    arith_mod.SubIOp = _make_binop("SubIOp")
    arith_mod.MulIOp = _make_binop("MulIOp")
    arith_mod.DivSIOp = _make_binop("DivSIOp")
    arith_mod.RemSIOp = _make_binop("RemSIOp")
    arith_mod.AddFOp = _make_binop("AddFOp")
    arith_mod.SubFOp = _make_binop("SubFOp")
    arith_mod.MulFOp = _make_binop("MulFOp")
    arith_mod.DivFOp = _make_binop("DivFOp")
    arith_mod.RemFOp = _make_binop("RemFOp")
    arith_mod.CmpIOp = _FakeCmpIOp
    arith_mod.CmpFOp = _FakeCmpFOp
    arith_mod.CmpIPredicate = _FakeCmpIPredicate
    arith_mod.CmpFPredicate = _FakeCmpFPredicate

    pto_mod.PIPE = _FakePIPE
    pto_mod.PipeAttr = _FakePipeAttr
    pto_mod.TLOAD = "TLOAD"
    pto_mod.TVEC = "TVEC"
    pto_mod.TSTORE_VEC = "TSTORE_VEC"
    for idx in range(8):
        setattr(pto_mod, f"EVENT_ID{idx}", _FakeEventAttr(idx))
    pto_mod.record_event = lambda r, w, e: None
    pto_mod.wait_event = lambda r, w, e: None
    pto_mod.barrier = lambda op: None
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

from mlir.dialects import arith, pto as _pto  # noqa: E402
from mlir.ir import (  # noqa: E402
    Context,
    F16Type,
    F32Type,
    IndexType,
    IntegerType,
    Location,
)
from ptodsl.api import scalar as s, synchronization as sync  # noqa: E402


class _MockRawVal:
    def __init__(self, ty):
        self.type = ty


class TestSynchronizationEvents(unittest.TestCase):
    def test_record_wait_pair_accepts_sequence_of_ints(self):
        events = []
        with (
            mock.patch.object(
                _pto,
                "record_event",
                side_effect=lambda r, w, e: events.append(("record", r, w, e)),
            ),
            mock.patch.object(
                _pto,
                "wait_event",
                side_effect=lambda r, w, e: events.append(("wait", r, w, e)),
            ),
        ):
            sync.record_wait_pair("LOAD", "VEC", [0, 1])

        self.assertEqual(
            events,
            [
                ("record", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID0),
                ("wait", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID0),
                ("record", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID1),
                ("wait", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID1),
            ],
        )

    def test_record_and_wait_event_accept_preresolved_event_attr_and_sequences(self):
        calls = []
        with (
            mock.patch.object(
                _pto,
                "record_event",
                side_effect=lambda r, w, e: calls.append(("record", r, w, e)),
            ),
            mock.patch.object(
                _pto,
                "wait_event",
                side_effect=lambda r, w, e: calls.append(("wait", r, w, e)),
            ),
        ):
            # Single pre-resolved event attr (non-iterable)
            sync.record_event("LOAD", "VEC", _pto.EVENT_ID2)
            sync.wait_event("LOAD", "VEC", _pto.EVENT_ID2)
            sync.record_wait_pair("LOAD", "VEC", _pto.EVENT_ID3)
            # Sequence of pre-resolved event attrs
            sync.record_event("LOAD", "VEC", (_pto.EVENT_ID0, _pto.EVENT_ID1))
            sync.wait_event("LOAD", "VEC", [_pto.EVENT_ID0, _pto.EVENT_ID1])

        self.assertEqual(
            calls,
            [
                ("record", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID2),
                ("wait", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID2),
                ("record", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID3),
                ("wait", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID3),
                ("record", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID0),
                ("record", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID1),
                ("wait", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID0),
                ("wait", _pto.TLOAD, _pto.TVEC, _pto.EVENT_ID1),
            ],
        )

    def test_invalid_event_ids_raise(self):
        with self.assertRaises(ValueError):
            sync.record_event("LOAD", "VEC", -1)
        with self.assertRaises(ValueError):
            sync.wait_event("LOAD", "VEC", 8)
        with self.assertRaises(ValueError):
            sync.record_wait_pair("LOAD", "VEC", [0, 9])
        with self.assertRaises(TypeError):
            sync.record_event("LOAD", "VEC", True)


class TestScalarFloatOps(unittest.TestCase):
    @contextlib.contextmanager
    def _record_arith_ops(self):
        recorded = []

        def _make_bin(name):
            def _ctor(lhs, rhs):
                recorded.append((name, None))
                return types.SimpleNamespace(result=_MockRawVal(lhs.type))

            return _ctor

        def _make_cmp(name):
            def _ctor(pred, lhs, rhs):
                recorded.append((name, pred))
                return types.SimpleNamespace(result=_MockRawVal("i1"))

            return _ctor

        bin_ops = (
            "AddIOp",
            "SubIOp",
            "MulIOp",
            "DivSIOp",
            "RemSIOp",
            "AddFOp",
            "SubFOp",
            "MulFOp",
            "DivFOp",
            "RemFOp",
        )
        with contextlib.ExitStack() as stack:
            for name in bin_ops:
                stack.enter_context(
                    mock.patch.object(arith, name, side_effect=_make_bin(name))
                )
            stack.enter_context(
                mock.patch.object(arith, "CmpIOp", side_effect=_make_cmp("CmpIOp"))
            )
            stack.enter_context(
                mock.patch.object(arith, "CmpFOp", side_effect=_make_cmp("CmpFOp"))
            )
            yield recorded

    def test_float_value_emits_float_arith_and_cmpf_ops(self):
        with Context(), Location.unknown():
            float_types = [F32Type.get(), F16Type.get(), "bf16"]
            for float_ty in float_types:
                a = s.Value(_MockRawVal(float_ty))
                b = s.Value(_MockRawVal(float_ty))
                raw_a = _MockRawVal(float_ty)

                with self._record_arith_ops() as recorded:
                    _ = a + b
                    _ = raw_a + b
                    _ = a - b
                    _ = raw_a - b
                    _ = a * b
                    _ = raw_a * b
                    _ = a / b
                    _ = raw_a / b
                    _ = a % b
                    _ = raw_a % b
                    _ = a < b
                    _ = a > b
                    _ = a <= b
                    _ = a >= b
                    _ = a == b
                    _ = a != b
                    _ = s.eq(a, b)
                    _ = s.lt(a, b)
                    _ = s.gt(a, b)
                    _ = s.ge(a, b)
                    with self.assertRaises(TypeError):
                        _ = a // b
                    with self.assertRaises(TypeError):
                        _ = raw_a // b

                self.assertEqual(
                    recorded,
                    [
                        ("AddFOp", None),
                        ("AddFOp", None),
                        ("SubFOp", None),
                        ("SubFOp", None),
                        ("MulFOp", None),
                        ("MulFOp", None),
                        ("DivFOp", None),
                        ("DivFOp", None),
                        ("RemFOp", None),
                        ("RemFOp", None),
                        ("CmpFOp", arith.CmpFPredicate.OLT),
                        ("CmpFOp", arith.CmpFPredicate.OGT),
                        ("CmpFOp", arith.CmpFPredicate.OLE),
                        ("CmpFOp", arith.CmpFPredicate.OGE),
                        ("CmpFOp", arith.CmpFPredicate.OEQ),
                        ("CmpFOp", arith.CmpFPredicate.UNE),
                        ("CmpFOp", arith.CmpFPredicate.OEQ),
                        ("CmpFOp", arith.CmpFPredicate.OLT),
                        ("CmpFOp", arith.CmpFPredicate.OGT),
                        ("CmpFOp", arith.CmpFPredicate.OGE),
                    ],
                )

    def test_int_value_still_emits_integer_arith_and_cmpi_ops(self):
        with Context(), Location.unknown():
            int_types = [IntegerType.get_signless(32), IndexType.get(), "i32"]
            for int_ty in int_types:
                a = s.Value(_MockRawVal(int_ty))
                b = s.Value(_MockRawVal(int_ty))
                raw_a = _MockRawVal(int_ty)

                with self._record_arith_ops() as recorded:
                    _ = a + b
                    _ = raw_a + b
                    _ = a - b
                    _ = raw_a - b
                    _ = a * b
                    _ = raw_a * b
                    _ = a // b
                    _ = raw_a // b
                    _ = a % b
                    _ = raw_a % b
                    _ = a < b
                    _ = a > b
                    _ = a <= b
                    _ = a >= b
                    _ = a == b
                    _ = a != b
                    _ = s.eq(a, b)
                    _ = s.lt(a, b)
                    _ = s.gt(a, b)
                    _ = s.ge(a, b)

                self.assertEqual(
                    recorded,
                    [
                        ("AddIOp", None),
                        ("AddIOp", None),
                        ("SubIOp", None),
                        ("SubIOp", None),
                        ("MulIOp", None),
                        ("MulIOp", None),
                        ("DivSIOp", None),
                        ("DivSIOp", None),
                        ("RemSIOp", None),
                        ("RemSIOp", None),
                        ("CmpIOp", arith.CmpIPredicate.slt),
                        ("CmpIOp", arith.CmpIPredicate.sgt),
                        ("CmpIOp", arith.CmpIPredicate.sle),
                        ("CmpIOp", arith.CmpIPredicate.sge),
                        ("CmpIOp", arith.CmpIPredicate.eq),
                        ("CmpIOp", arith.CmpIPredicate.ne),
                        ("CmpIOp", arith.CmpIPredicate.eq),
                        ("CmpIOp", arith.CmpIPredicate.slt),
                        ("CmpIOp", arith.CmpIPredicate.sgt),
                        ("CmpIOp", arith.CmpIPredicate.sge),
                    ],
                )

    def test_no_duplicate_int8_branch_in_scalar_getattr(self):
        tree = ast.parse(SCALAR_PATH.read_text(encoding="utf-8"))
        getattr_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
        )
        int8_checks = 0
        for node in ast.walk(getattr_fn):
            if (
                isinstance(node, ast.Compare)
                and len(node.comparators) == 1
                and isinstance(node.comparators[0], ast.Constant)
                and node.comparators[0].value == "int8"
            ):
                int8_checks += 1
        self.assertEqual(
            int8_checks, 1, "Expected exactly one `int8` branch in scalar.__getattr__"
        )


if __name__ == "__main__":
    unittest.main()
