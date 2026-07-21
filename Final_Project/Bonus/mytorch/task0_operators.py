"""
本文件我们给出一个基本完善的Tensor类
你可以将hw5的对应代码复制到这里
"""

import numpy as np
from typing import List, Optional, Tuple, Union
from .device import cpu, Device
from .basic_operator import Op, Value
from .task0_autodiff import compute_gradient_of_variables


class Tensor(Value):
    __array_priority__ = 100
    grad: "Tensor"

    def __init__(
        self,
        array,
        *,
        device: Optional[Device] = None,
        dtype=None,
        requires_grad=True,
        **kwargs
    ):
        if isinstance(array, Tensor):
            if device is None:
                device = array.device
            if dtype is None:
                dtype = array.dtype
            if device == array.device and dtype == array.dtype:
                cached_data = array.realize_cached_data()
            else:
                cached_data = Tensor._array_from_numpy(
                    array.numpy(), device=device, dtype=dtype
                )
        else:
            device = device if device else cpu()
            cached_data = Tensor._array_from_numpy(array, device=device, dtype=dtype)

        self._init(
            None,
            [],
            cached_data=cached_data,
            requires_grad=requires_grad,
        )

    @staticmethod
    def _array_from_numpy(numpy_array, device, dtype):
        return np.array(numpy_array, dtype=dtype)

    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"]):
        tensor = Tensor.__new__(Tensor)
        tensor._init(op, inputs)
        if not tensor.requires_grad:
            return tensor.detach()
        tensor.realize_cached_data()
        return tensor

    @classmethod
    def make_const(cls, data, requires_grad=False):
        tensor = cls.__new__(cls)
        tensor._init(
            None,
            [],
            cached_data=(
                data if not isinstance(data, Tensor) else data.realize_cached_data()
            ),
            requires_grad=requires_grad,
        )
        return tensor

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, value):
        assert isinstance(value, Tensor)
        assert value.dtype == self.dtype, "%s %s" % (
            value.dtype,
            self.dtype,
        )
        self.cached_data = value.realize_cached_data()

    def detach(self):
        return type(self).make_const(self.realize_cached_data())

    @property
    def shape(self):
        return self.realize_cached_data().shape

    @property
    def dtype(self):
        return self.realize_cached_data().dtype

    @property
    def device(self):
        return cpu()

    def backward(self, out_grad=None):
        def constant(*shape, c=1.0, device=None, dtype="float32", requires_grad=False):
            device = cpu() if device is None else device
            array = device.ones(*shape, dtype=dtype) * c
            return Tensor(
                array, device=device, dtype=dtype, requires_grad=requires_grad
            )

        def ones(*shape, device=None, dtype="float32", requires_grad=False):
            return constant(
                *shape, c=1.0, device=device, dtype=dtype, requires_grad=requires_grad
            )

        if out_grad is None:
            out_grad = ones(*self.shape, dtype=self.dtype, device=self.device)
        compute_gradient_of_variables(self, out_grad)

    def __repr__(self):
        return "Tensor(" + str(self.realize_cached_data()) + ")"

    def __str__(self):
        return self.realize_cached_data().__str__()

    def numpy(self):
        data = self.realize_cached_data()

        return data

    def __add__(self, other):
        if isinstance(other, Tensor):
            return EWiseAdd()(self, other)
        else:
            return AddScalar(other)(self)

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return EWiseMul()(self, other)
        else:
            return MulScalar(other)(self)

    def __pow__(self, other):
        if isinstance(other, Tensor):
            return EWisePow()(self, other)
        else:
            return PowerScalar(other)(self)

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return EWiseAdd()(self, Negate()(other))
        else:
            return AddScalar(-other)(self)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return EWiseDiv()(self, other)
        else:
            return DivScalar(other)(self)

    def __rtruediv__(self, other):
        return other * (self**-1)

    def __matmul__(self, other):
        return MatMul()(self, other)

    def __rmatmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(
                other, device=self.device, dtype=self.dtype, requires_grad=False
            )
        return MatMul()(other, self)

    def matmul(self, other):
        return MatMul()(self, other)

    def sum(self, axes=None):
        return Summation(axes)(self)

    def broadcast_to(self, shape):
        return BroadcastTo(shape)(self)

    def reshape(self, shape):
        return Reshape(shape)(self)

    def __neg__(self):
        return Negate()(self)

    def transpose(self, axes=None):
        return Transpose(axes)(self)

    __radd__ = __add__
    __rmul__ = __mul__


class TensorOp(Op):
    def __call__(self, *args):
        return Tensor.make_from_op(self, args)


class EWiseAdd(TensorOp):
    def compute(self, a: np.ndarray, b: np.ndarray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: np.ndarray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: np.ndarray, b: np.ndarray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: np.ndarray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class PowerScalar(TensorOp):
    """逐点乘方，用标量做指数"""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: np.ndarray) -> np.ndarray:
        return a**self.scalar

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * self.scalar * (a ** (self.scalar - 1))


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWisePow(TensorOp):
    """逐点乘方"""

    def compute(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a**b

    def gradient(self, out_grad, node):
        if not isinstance(node.inputs[0], Tensor) or not isinstance(
            node.inputs[1], Tensor
        ):
            raise ValueError("Both inputs must be tensors.")

        a, b = node.inputs[0], node.inputs[1]
        grad_a = out_grad * b * (a ** (b - 1))
        grad_b = out_grad * (a**b) * log(a)
        return grad_a, grad_b


def power(a, b):
    return EWisePow()(a, b)


class EWiseDiv(TensorOp):
    """逐点相除"""

    def compute(self, a, b):
        return a / b

    def gradient(self, out_grad, node):
        a, b = node.inputs[0], node.inputs[1]
        grad_a = out_grad / b
        grad_b = -out_grad * a / (b**2)
        return grad_a, grad_b


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):

    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        return a / self.scalar

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad / self.scalar


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):

    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        if self.axes is None:
            dimen = list(range(len(a.shape)))
            dimen[-1], dimen[-2] = -2, -1
            return np.transpose(a, dimen)
        else:
            dimen = list(range(len(a.shape)))
            dimen[self.axes[0]], dimen[self.axes[1]] = self.axes[1], self.axes[0]
            return np.transpose(a, dimen)

    def gradient(self, out_grad, node):
        if self.axes is None:
            return out_grad.transpose([-1, -2])
        else:
            return out_grad.transpose(self.axes)


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):

    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        return np.reshape(a, self.shape)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        cached_data = a.realize_cached_data()
        return out_grad.reshape(cached_data.shape)


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):

    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        return np.broadcast_to(a, self.shape)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        a_shape = a.shape
        output_shape = out_grad.shape
        axes = []
        a_idx = len(a_shape) - 1
        for output_idx in range(len(output_shape) - 1, -1, -1):
            if a_idx < 0:
                axes.append(output_idx)
                continue
            if output_shape[output_idx] != a_shape[a_idx]:
                axes.append(output_idx)
            a_idx -= 1
        out_grad = summation(out_grad, tuple(axes))
        return reshape(out_grad, a_shape)


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):

    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        if self.axes is None:
            return np.sum(a)
        else:
            return np.sum(a, axis=self.axes)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        a_shape = a.shape
        out_shape = out_grad.shape
        axes_shape = list(a_shape)
        if self.axes is not None:
            axes = self.axes
            for i in self.axes:
                axes_shape[i] = 1
            grad = reshape(out_grad, axes_shape)
        else:
            grad = out_grad
        return broadcast_to(grad, a_shape)


def summation(a, axes=None):
    return Summation(axes)(a)


def _sum_to_shape(tensor, shape):
    """Reduce broadcast dimensions until ``tensor`` has ``shape``."""
    if tensor.shape == shape:
        return tensor

    leading = len(tensor.shape) - len(shape)
    axes = list(range(leading))
    axes.extend(
        leading + index
        for index, (actual, expected) in enumerate(zip(tensor.shape[leading:], shape))
        if expected == 1 and actual != 1
    )
    if axes:
        tensor = summation(tensor, tuple(axes))
    if tensor.shape != shape:
        tensor = reshape(tensor, shape)
    return tensor


class MatMul(TensorOp):

    def compute(self, a, b):
        return np.matmul(a, b)

    def gradient(self, out_grad, node):
        a, b = node.inputs[0], node.inputs[1]
        grad_a = _sum_to_shape(matmul(out_grad, transpose(b)), a.shape)
        grad_b = _sum_to_shape(matmul(transpose(a), out_grad), b.shape)
        return grad_a, grad_b


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):

    def compute(self, a):
        return -a

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * (-1)


def negate(a):
    return Negate()(a)


class Log(TensorOp):

    def compute(self, a):
        return np.log(a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad / a


def log(a):
    return Log()(a)


class Exp(TensorOp):

    def compute(self, a):
        return np.exp(a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * exp(a)


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):

    def compute(self, a):
        return np.maximum(0, a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * (a > 0)


def relu(a):
    return ReLU()(a)
