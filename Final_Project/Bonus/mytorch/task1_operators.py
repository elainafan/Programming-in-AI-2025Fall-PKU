"""
此次作业借鉴和参考了Needle项目 https://github.com/dlsyscourse/lecture5
本文件我们给出一个基本完善的Tensor类，但是缺少梯度计算的功能
你需要把梯度计算所需要的运算的正反向计算补充完整
一共有12*2处
当你填写好之后，可以调用test_task1_*****.py中的函数进行测试
"""

import numpy as np
from typing import List, Optional, Tuple, Union

try:
    import mytensor

    _mytensor_available = True
except ImportError:
    import warnings

    warnings.warn("mytensor not found, falling back to CPU/NumPy completely.")
    _mytensor_available = False

from .device import cpu, Device, gpu, GPUDevice
from .basic_operator import Op, Value


class Tensor(Value):
    __array_priority__ = 100

    def __init__(
        self,
        array,
        *,
        device: Optional[Device] = None,
        dtype=None,
        requires_grad=True,
        **kwargs
    ):

        # Check if input is mytensor.Tensor and no device specified -> infer GPU
        if device is None:
            if _mytensor_available and isinstance(array, mytensor.Tensor):
                device = gpu()
            else:
                device = cpu()

        if isinstance(array, Tensor):
            if dtype is None:
                dtype = array.dtype
            if device == array.device and dtype == array.dtype:
                cached_data = array.realize_cached_data()
            else:
                # Cross-device transfer or cast
                # If target is GPU, we convert numpy -> mytensor
                if isinstance(device, GPUDevice) and _mytensor_available:
                    cached_data = mytensor.Tensor.from_numpy(array.numpy())
                else:
                    cached_data = np.array(array.numpy(), dtype=dtype)
        else:
            # Create from raw data (list or numpy)
            if isinstance(device, GPUDevice) and _mytensor_available:
                # If input is already numpy
                if isinstance(array, np.ndarray):
                    cached_data = mytensor.Tensor.from_numpy(array.astype(np.float32))
                elif isinstance(array, mytensor.Tensor):
                    cached_data = array  # Already on device
                else:
                    cached_data = mytensor.Tensor.from_numpy(
                        np.array(array, dtype=np.float32)
                    )
            else:
                cached_data = np.array(array, dtype=dtype)

        self._init(
            None,
            [],
            cached_data=cached_data,
            requires_grad=requires_grad,
        )

    @staticmethod
    def _array_from_numpy(numpy_array, device, dtype):
        if isinstance(device, GPUDevice) and _mytensor_available:
            return mytensor.Tensor.from_numpy(np.asarray(numpy_array, dtype=np.float32))
        return np.array(numpy_array, dtype=dtype)

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, value):
        if not isinstance(value, Tensor):
            raise TypeError("Tensor.data must be assigned from another Tensor")
        self.cached_data = value.realize_cached_data()

    def detach(self):
        return type(self).make_const(self.realize_cached_data(), requires_grad=False)

    @property
    def device(self):
        if _mytensor_available and isinstance(self.cached_data, mytensor.Tensor):
            return gpu()  # Simply assume it is GPU for now as mytensor default
        return cpu()

    @property
    def shape(self):
        data = self.realize_cached_data()
        if _mytensor_available and isinstance(data, mytensor.Tensor):
            return data.shape()
        return data.shape

    @property
    def dtype(self):
        data = self.realize_cached_data()
        if _mytensor_available and isinstance(data, mytensor.Tensor):
            return np.dtype(np.float32)
        return data.dtype

    def numpy(self):
        data = self.realize_cached_data()
        if _mytensor_available and isinstance(data, mytensor.Tensor):
            return data.numpy()
        return data

    def backward(self, out_grad=None):
        from .task2_autodiff import compute_gradient_of_variables

        if out_grad is None:
            out_grad = Tensor(
                np.ones(self.shape, dtype=np.float32),
                device=self.device,
                requires_grad=False,
            )
        elif not isinstance(out_grad, Tensor):
            out_grad = Tensor(out_grad, device=self.device, requires_grad=False)
        compute_gradient_of_variables(self, out_grad)

    def __repr__(self):
        return "Tensor(" + str(self.realize_cached_data()) + ")"

    def __str__(self):
        return self.realize_cached_data().__str__()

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

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return EWiseDiv()(self, other)
        else:
            return DivScalar(other)(self)

    def __matmul__(self, other):
        return MatMul()(self, other)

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

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Negate()(self) + other

    def __rtruediv__(self, other):
        return other * (self**-1)

    def __rmatmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(
                other, device=self.device, dtype=self.dtype, requires_grad=False
            )
        return MatMul()(other, self)

    def transpose(self, axes=None):
        return Transpose(axes)(self)


class TensorOp(Op):

    def __call__(self, *args):
        tensor_cls = type(args[0])
        return tensor_cls.make_from_op(self, args)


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
        return a * (1.0 / self.scalar)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * (1.0 / self.scalar)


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
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.reshape(self.shape)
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
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.matmul(b)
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
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.neg()
        return -a

    def gradient(self, out_grad, node):
        return -out_grad


def negate(a):
    return Negate()(a)


class Log(TensorOp):

    def compute(self, a):
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.log()
        return np.log(a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad / a


def log(a):
    return Log()(a)


class Exp(TensorOp):

    def compute(self, a):
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.exp()
        return np.exp(a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * exp(a)


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):

    def compute(self, a):
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.relu_forward()
        return np.maximum(0, a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        # Use relu_backward if on GPU?
        # But backward op needs (input, grad)
        # Here we return tensor node for autodiff graph.
        # Constructing graph: out_grad * (a>0)
        # If on GPU, we can implement strict ReluBackward op or compose.
        # But (a>0) is hard to represent if MyTensor doesn't support comparison.
        # MyTensor doesn't support > operator yet.
        # So we MUST implement ReluGradient op or similar.
        # Or expose relu_backward.
        # Let's use a ReluGradient Op.
        return ReluGradient()(a, out_grad)


class ReluGradient(TensorOp):

    def compute(self, a, grad):
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return mytensor.Tensor.relu_backward(a, grad)
        # CPU fallback
        out = (a > 0) * grad
        return out

    def gradient(self, out_grad, node):
        raise NotImplementedError("Higher order derivative for ReLU not impl")


def relu(a):
    return ReLU()(a)


# --- New ops for CNN ---


class TupleGetItem(TensorOp):

    def __init__(self, index):
        self.index = index

    def compute(self, tuple_data):
        return tuple_data[self.index]

    def gradient(self, out_grad, node):
        raise NotImplementedError()


class Conv2dRaw(TensorOp):

    def __init__(self, stride, padding):
        self.stride = stride
        self.padding = padding

    def compute(self, input, weight, bias):
        # input: NCHW, weight: KCKH KW, bias: K
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            s_h, s_w = self.stride
            p_h, p_w = self.padding
            return input.conv2d(weight, bias, s_h, s_w, p_h, p_w)
        raise NotImplementedError("CPU Conv2d not implemented")

    def gradient(self, out_grad, node):
        input, weight, bias = node.inputs
        back_node = Conv2dBackprop(self.stride, self.padding)(
            input, weight, bias, out_grad
        )
        return [
            TupleGetItem(0)(back_node),
            TupleGetItem(1)(back_node),
            TupleGetItem(2)(back_node),
        ]


class Conv2dBackprop(TensorOp):

    def __init__(self, stride, padding):
        self.stride = stride
        self.padding = padding

    def compute(self, input, weight, bias, out_grad):
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            s_h, s_w = self.stride
            p_h, p_w = self.padding
            # returns tuple(input_grad, weight_grad, bias_grad)
            return mytensor.Tensor.conv2d_backward(
                input, weight, out_grad, s_h, s_w, p_h, p_w
            )
        raise NotImplementedError("CPU Conv2dBackward not implemented")

    def gradient(self, out_grad, node):
        # Higher order not needed for Task3
        raise NotImplementedError()


def conv2d(input, weight, bias, stride=1, padding=0):
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    return Conv2dRaw(stride, padding)(input, weight, bias)


class MaxPool2d(TensorOp):

    def __init__(self, kernel_size, stride):
        self.kernel_size = kernel_size  # (kh, kw)
        self.stride = stride  # (sh, sw)

    def compute(self, input):
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            kh, kw = self.kernel_size
            sh, sw = self.stride
            return input.max_pool2d(kh, kw, sh, sw)
        raise NotImplementedError("CPU MaxPool not implemented")

    def gradient(self, out_grad, node):
        input = node.inputs[0]
        output = node  # The output of forward pass is the node itself (wrapper).
        # Wait, node is a Tensor (Value). Yes.
        # But compute returns numpy array (cached_data).
        # We need the forward output tensor.
        # autodiff passes 'node' which is the Tensor output of this op.
        return MaxPool2dGradient(self.kernel_size, self.stride)(input, node, out_grad)


class MaxPool2dGradient(TensorOp):

    def __init__(self, kernel_size, stride):
        self.kernel_size = kernel_size
        self.stride = stride

    def compute(self, input, output, out_grad):
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            kh, kw = self.kernel_size
            sh, sw = self.stride
            return mytensor.Tensor.max_pool2d_backward(
                input, output, out_grad, kh, kw, sh, sw
            )
        raise NotImplementedError()

    def gradient(self, out_grad, node):
        raise NotImplementedError()


def max_pool2d(input, kernel_size, stride=None):
    if stride is None:
        stride = kernel_size
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    return MaxPool2d(kernel_size, stride)(input)


class Flatten(TensorOp):

    def compute(self, a):
        if _mytensor_available and isinstance(a, mytensor.Tensor):
            return a.flatten()
        return a.reshape((a.shape[0], -1))  # Numpy flatten batch

    def gradient(self, out_grad, node):
        input = node.inputs[0]
        return reshape(out_grad, input.shape)


def flatten(a):
    return Flatten()(a)


class Linear(TensorOp):

    def compute(self, input, weight, bias):
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            return input.linear(weight, bias)
        # CPU
        return input @ weight.T + bias

    def gradient(self, out_grad, node):
        input, weight, bias = node.inputs
        back_node = LinearBackprop()(input, weight, bias, out_grad)
        return [
            TupleGetItem(0)(back_node),
            TupleGetItem(1)(back_node),
            TupleGetItem(2)(back_node),
        ]


class LinearBackprop(TensorOp):

    def compute(self, input, weight, bias, out_grad):
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            return mytensor.Tensor.linear_backward(input, weight, out_grad)
        # CPU
        # out_grad: [N, out]
        # input: [N, in]
        # weight: [out, in]
        # bias: [out]

        # dInput = out_grad @ W
        d_input = out_grad @ weight
        # dWeight = out_grad.T @ Input
        d_weight = out_grad.T @ input
        # dBias = sum(out_grad, 0)
        d_bias = np.sum(out_grad, axis=0)
        return d_input, d_weight, d_bias

    def gradient(self, out_grad, node):
        raise NotImplementedError()


def linear(input, weight, bias):
    return Linear()(input, weight, bias)


class CrossEntropy(TensorOp):

    def compute(self, input, target):
        # input: logits [N, C]
        # target: labels [N, C] (One-Hot)
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            return input.cross_entropy(target)

        # CPU Implementation
        # Stability trick: subtract max
        max_logits = np.max(input, axis=1, keepdims=True)
        shifted_logits = input - max_logits
        log_sum_exp = np.log(np.sum(np.exp(shifted_logits), axis=1, keepdims=True))
        log_probs = shifted_logits - log_sum_exp

        # Target usually one-hot
        # sum(-target * log_probs) / N
        N = input.shape[0]
        loss = -np.sum(target * log_probs) / N
        return np.array([loss], dtype=np.float32)

    def gradient(self, out_grad, node):
        input, target = node.inputs
        return CrossEntropyGradient()(input, target, out_grad)


class CrossEntropyGradient(TensorOp):

    def compute(self, input, target, out_grad):
        if _mytensor_available and isinstance(input, mytensor.Tensor):
            grad = mytensor.Tensor.cross_entropy_backward(input, target)
            # C++ backend strict shape check: grad [N, C], out_grad [1]
            # out_grad is mytensor.Tensor, shape is a method
            shape = out_grad.shape() if callable(out_grad.shape) else out_grad.shape

            if len(shape) == 1 and shape[0] == 1:
                return grad * float(out_grad.numpy()[0])
            return grad * out_grad

        # CPU Implementation
        # grad = (softmax(z) - y) / N
        max_logits = np.max(input, axis=1, keepdims=True)
        shifted_logits = input - max_logits
        exp_logits = np.exp(shifted_logits)
        softmax = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        N = input.shape[0]
        grad = (softmax - target) / N

        # Multiply by out_grad (scalar loss gradient)
        # out_grad is usually shape (1,)
        return grad * out_grad

    def gradient(self, out_grad, node):

        raise NotImplementedError()


def cross_entropy(input, target):
    return CrossEntropy()(input, target)
