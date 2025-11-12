"""Operatpr table."""
# Global operator table.
from numbers import Number
from typing import Optional, List
from .autograd import NDArray
from .autograd import Op, Tensor, Value, TensorOp
from .autograd import TensorTuple, TensorTupleOp
import numpy

from .backend_selection import array_api, NDArray


class MakeTensorTuple(TensorTupleOp):
    def compute(self, *args) -> tuple:
        return tuple(args)

    def gradient(self, out_grad, node):
        assert isinstance(out_grad, TensorTuple)
        return tuple(*[out_grad[i] for i in range(len(out_grad))])


def make_tuple(*args):
    return MakeTensorTuple()(*args)


class TupleGetItem(TensorOp):
    def __init__(self, index):
        self.index = index

    def __call__(self, a: TensorTuple, fold_const=True) -> Value:
        assert isinstance(a, TensorTuple)
        # constant folding
        if fold_const and isinstance(a.op, MakeTensorTuple):
            return a.inputs[self.index]
        return Tensor.make_from_op(self, [a])

    def compute(self, a):
        return a[self.index]

    def gradient(self, out_grad, node):
        index = self.index
        in_grad = []
        for i, value in enumerate(node.inputs[0]):
            if i != index:
                in_grad.append(init.zeros_like(value))
            else:
                in_grad.append(out_grad)
        return MakeTensorTuple()(*in_grad)


def tuple_get_item(value, index):
    return TupleGetItem(index)(value)


class FusedAddScalars(TensorTupleOp):
    def __init__(self, c0: float, c1: float):
        self.c0 = c0
        self.c1 = c1

    def compute(self, a):
        return a + self.c0, a + self.c1

    def gradient(self, out_grad, node):
        return out_grad[0] + out_grad[1]


def fused_add_scalars(x, c0, c1):
    return FusedAddScalars(c0, c1)(x)


class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        ### BEGIN SOLUTION
        return a ** self.scalar
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return out_grad * self.scalar * PowerScalar(self.scalar - 1)(node.inputs[0])
        ### END SOLUTION


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
        ### BEGIN SOLUTION
        return a / b
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        lhs, rhs = node.inputs
        return out_grad / rhs, -out_grad * lhs / (rhs * rhs)
        ### END SOLUTION


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        ### BEGIN SOLUTION
        return a / self.scalar
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return out_grad / self.scalar
        ### END SOLUTION


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN SOLUTION
        if self.axes is None:
            axes = (a.ndim - 2, a.ndim - 1)
        else:
            axes = self.axes
        return array_api.swapaxes(a, axes[0], axes[1])
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return Transpose(axes=self.axes)(out_grad)
        ### END SOLUTION


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN SOLUTION
        return array_api.reshape(a, self.shape)
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return Reshape(node.inputs[0].shape)(out_grad)
        ### END SOLUTION


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        return array_api.broadcast_to(a, self.shape)

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        input_dims = node.inputs[0].shape
        output_dims = node.op.shape

        if len(input_dims) > 0:
            axes = [x for x in range(len(output_dims) - len(input_dims))]
            axes += [
                len(output_dims) - j - 1
                for j in range(len(input_dims))
                if output_dims[-j - 1] != input_dims[-j - 1]
            ]
            return Reshape(input_dims)(Summation(axes=tuple(axes))(out_grad))
        else:
            return Reshape(input_dims)(Summation()(out_grad).reshape(input_dims))
        ### END SOLUTION


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN SOLUTION
        return a.sum(axis=self.axes)
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        dim_size = len(out_grad.shape)
        if dim_size > 0:
            axes = node.inputs[0].shape
            shape = [axes[i] if i not in self.axes else 1 for i in range(len(axes))]
            return BroadcastTo(node.inputs[0].shape)(Reshape(shape)(out_grad))
        else:
            return BroadcastTo(node.inputs[0].shape)(out_grad)
        ### END SOLUTION


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        ### BEGIN SOLUTION
        return a @ b
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        lhs, rhs = node.inputs
        d_lhs, d_rhs = (
            out_grad @ transpose(rhs, axes=None),
            transpose(lhs, axes=None) @ out_grad,
        )
        if len(d_lhs.shape) > len(lhs.shape):
            d_lhs = summation(
                d_lhs, axes=tuple(range(len(d_lhs.shape) - len(lhs.shape)))
            )
        if len(d_rhs.shape) > len(rhs.shape):
            d_rhs = summation(
                d_rhs, axes=tuple(range(len(d_rhs.shape) - len(rhs.shape)))
            )
        return d_lhs, d_rhs
        ### END SOLUTION


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        ### BEGIN SOLUTION
        return -a
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return -out_grad
        ### END SOLUTION


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        ### BEGIN SOLUTION
        return array_api.log(a)
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return out_grad / node.inputs[0]
        ### END SOLUTION


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        ### BEGIN SOLUTION
        return array_api.exp(a)
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return exp(node.inputs[0]) * out_grad
        ### END SOLUTION


def exp(a):
    return Exp()(a)


# TODO
class ReLU(TensorOp):
    def compute(self, a):
        ### BEGIN SOLUTION
        return array_api.maximum(0, a)
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        return out_grad * (node.inputs[0].cached_data > 0)
        ### END SOLUTION


def relu(a):
    return ReLU()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, Z):
        ### BEGIN SOLUTION
        return array_api.log(
            array_api.sum(
                array_api.exp(Z - Z.max(axis=self.axes, keepdims=True)), axis=self.axes
            )
        ) + Z.max(axis=self.axes)
        ### END SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN SOLUTION
        in_shape = node.inputs[0].shape

        if self.axes is not None:
            out_axes = node.inputs[0].shape
            shape = [
                out_axes[i] if i not in self.axes else 1 for i in range(len(out_axes))
            ]
            softmax = Exp()(node.inputs[0] - node.reshape(shape).broadcast_to(in_shape))
            return out_grad.reshape(shape).broadcast_to(in_shape) * softmax
        else:
            softmax = Exp()(node.inputs[0] - node.broadcast_to(in_shape))
            return out_grad.broadcast_to(in_shape) * softmax
        ## END SOLUTION


def logsumexp(a, axes=None):
    return LogSumExp(axes=axes)(a)