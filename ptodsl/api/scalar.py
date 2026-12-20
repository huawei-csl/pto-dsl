from mlir.dialects import arith
from mlir.ir import F16Type, F32Type, IndexType, IntegerType, Location

from ..utils.codegen import with_loc, apply_loc


def _unwrap(value):
    if isinstance(value, Value):
        return value.raw
    return value


def _is_float_type(ty):
    if ty is None:
        return False
    for mlir_float_cls in (F32Type, F16Type):
        if hasattr(mlir_float_cls, "isinstance"):
            try:
                if mlir_float_cls.isinstance(ty):
                    return True
            except TypeError:
                pass
    ty_str = str(ty).strip().lower()
    return ty_str in ("f16", "bf16", "f32", "f64") or (
        ty_str.startswith("f8") or ty_str.startswith("f4")
    )


def _is_float_operands(lhs, rhs):
    return _is_float_type(getattr(lhs, "type", None)) or _is_float_type(
        getattr(rhs, "type", None)
    )


def _cmp_values(lhs, rhs, int_pred, float_pred):
    lhs_raw = _unwrap(lhs)
    rhs_raw = _unwrap(rhs)
    if _is_float_operands(lhs_raw, rhs_raw):
        return Value(arith.CmpFOp(float_pred, lhs_raw, rhs_raw).result)
    return Value(arith.CmpIOp(int_pred, lhs_raw, rhs_raw).result)


@apply_loc
class Value:
    # TODO: generalize to more comprehensive wrappers like
    # https://github.com/makslevental/mlir-python-extras/blob/0.0.8.2/mlir/extras/dialects/ext/arith.py
    def __init__(self, raw):
        self.raw = raw

    def __mul__(self, other):
        lhs, rhs = _unwrap(self), _unwrap(other)
        op = arith.MulFOp if _is_float_operands(lhs, rhs) else arith.MulIOp
        return Value(op(lhs, rhs).result)

    def __rmul__(self, other):
        lhs, rhs = _unwrap(other), _unwrap(self)
        op = arith.MulFOp if _is_float_operands(lhs, rhs) else arith.MulIOp
        return Value(op(lhs, rhs).result)

    def __add__(self, other):
        lhs, rhs = _unwrap(self), _unwrap(other)
        op = arith.AddFOp if _is_float_operands(lhs, rhs) else arith.AddIOp
        return Value(op(lhs, rhs).result)

    def __radd__(self, other):
        lhs, rhs = _unwrap(other), _unwrap(self)
        op = arith.AddFOp if _is_float_operands(lhs, rhs) else arith.AddIOp
        return Value(op(lhs, rhs).result)

    def __sub__(self, other):
        lhs, rhs = _unwrap(self), _unwrap(other)
        op = arith.SubFOp if _is_float_operands(lhs, rhs) else arith.SubIOp
        return Value(op(lhs, rhs).result)

    def __rsub__(self, other):
        lhs, rhs = _unwrap(other), _unwrap(self)
        op = arith.SubFOp if _is_float_operands(lhs, rhs) else arith.SubIOp
        return Value(op(lhs, rhs).result)

    def __floordiv__(self, other):
        lhs, rhs = _unwrap(self), _unwrap(other)
        if _is_float_operands(lhs, rhs):
            raise TypeError(
                "Floor division (//) is not supported for floating-point scalars; use / instead."
            )
        return Value(arith.DivSIOp(lhs, rhs).result)

    def __rfloordiv__(self, other):
        lhs, rhs = _unwrap(other), _unwrap(self)
        if _is_float_operands(lhs, rhs):
            raise TypeError(
                "Floor division (//) is not supported for floating-point scalars; use / instead."
            )
        return Value(arith.DivSIOp(lhs, rhs).result)

    def __truediv__(self, other):
        return Value(arith.DivFOp(_unwrap(self), _unwrap(other)).result)

    def __rtruediv__(self, other):
        return Value(arith.DivFOp(_unwrap(other), _unwrap(self)).result)

    def __mod__(self, other):
        lhs, rhs = _unwrap(self), _unwrap(other)
        op = arith.RemFOp if _is_float_operands(lhs, rhs) else arith.RemSIOp
        return Value(op(lhs, rhs).result)

    def __rmod__(self, other):
        lhs, rhs = _unwrap(other), _unwrap(self)
        op = arith.RemFOp if _is_float_operands(lhs, rhs) else arith.RemSIOp
        return Value(op(lhs, rhs).result)

    @staticmethod
    def _cmp(lhs, rhs, predicate, float_predicate=None):
        if float_predicate is not None:
            return _cmp_values(lhs, rhs, predicate, float_predicate)
        return Value(arith.CmpIOp(predicate, _unwrap(lhs), _unwrap(rhs)).result)

    def __lt__(self, other):
        return Value._cmp(self, other, arith.CmpIPredicate.slt, arith.CmpFPredicate.OLT)

    def __gt__(self, other):
        return Value._cmp(self, other, arith.CmpIPredicate.sgt, arith.CmpFPredicate.OGT)

    def __le__(self, other):
        return Value._cmp(self, other, arith.CmpIPredicate.sle, arith.CmpFPredicate.OLE)

    def __ge__(self, other):
        return Value._cmp(self, other, arith.CmpIPredicate.sge, arith.CmpFPredicate.OGE)

    def __eq__(self, other):
        return Value._cmp(self, other, arith.CmpIPredicate.eq, arith.CmpFPredicate.OEQ)

    def __ne__(self, other):
        return Value._cmp(self, other, arith.CmpIPredicate.ne, arith.CmpFPredicate.UNE)

    def __getattr__(self, item):
        return getattr(self.raw, item)


def wrap_value(value):
    if isinstance(value, Value):
        return value
    return Value(value)


def __getattr__(name):
    if name == "bool":
        return IntegerType.get_signless(1)
    if name == "float32":
        return F32Type.get()
    if name == "float16":
        return F16Type.get()
    if name == "int64":
        return IntegerType.get_signless(64)
    if name == "int32":
        return IntegerType.get_signless(32)
    if name == "int16":
        return IntegerType.get_signless(16)
    if name == "int8":
        return IntegerType.get_signless(8)
    if name == "uint32":
        return IntegerType.get_unsigned(32)
    if name == "uint8":
        return IntegerType.get_unsigned(8)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


@with_loc
def const(value, type=None):
    if type is None:
        type = IndexType.get()
    return Value(arith.ConstantOp(type, value).result)


@with_loc
def index_cast(value, index_type=IndexType):
    if hasattr(index_type, "get"):
        dst = index_type.get()
    else:
        dst = index_type
    return Value(arith.IndexCastOp(dst, _unwrap(value)).result)


@with_loc
def ceil_div(a, b):
    return Value(arith.CeilDivSIOp(_unwrap(a), _unwrap(b)).result)


@with_loc
def div_s(a, b):
    return Value(arith.DivSIOp(_unwrap(a), _unwrap(b)).result)


@with_loc
def rem_s(a, b):
    return Value(arith.RemSIOp(_unwrap(a), _unwrap(b)).result)


@with_loc
def min_u(a, b):
    return Value(arith.MinUIOp(_unwrap(a), _unwrap(b)).result)


@with_loc
def eq(a, b):
    return _cmp_values(a, b, arith.CmpIPredicate.eq, arith.CmpFPredicate.OEQ)


@with_loc
def lt(a, b):
    return _cmp_values(a, b, arith.CmpIPredicate.slt, arith.CmpFPredicate.OLT)


@with_loc
def gt(a, b):
    return _cmp_values(a, b, arith.CmpIPredicate.sgt, arith.CmpFPredicate.OGT)


@with_loc
def ge(a, b):
    return _cmp_values(a, b, arith.CmpIPredicate.sge, arith.CmpFPredicate.OGE)


@with_loc
def select(cond, true_val, false_val):
    return Value(
        arith.SelectOp(_unwrap(cond), _unwrap(true_val), _unwrap(false_val)).result
    )


@with_loc
def truncf(value, target_type):
    """Truncate a floating-point scalar to a narrower float type (e.g. f32 → f16).

    Returns a raw MLIR value suitable for use as a tile scalar operand
    (e.g. with tile.muls / tile.adds).
    """
    return arith.TruncFOp(target_type, _unwrap(value)).result


__all__ = [
    "Value",
    "_unwrap",
    "wrap_value",
    "const",
    "index_cast",
    "ceil_div",
    "div_s",
    "rem_s",
    "min_u",
    "eq",
    "lt",
    "gt",
    "ge",
    "select",
    "truncf",
]
