"""The module.
"""
from typing import List
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np


class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""


def _unpack_params(value: object) -> List[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> List["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    def __init__(self):
        self.training = True

    def parameters(self) -> List[Tensor]:
        """Return the list of parameters in the module."""
        return _unpack_params(self.__dict__)

    def _children(self) -> List["Module"]:
        return _child_modules(self.__dict__)

    def eval(self):
        self.training = False
        for m in self._children():
            m.training = False

    def train(self):
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x):
        return x


class Linear(Module):
    def __init__(
        self, in_features, out_features, bias=True, device=None, dtype="float32"
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        ### BEGIN SOLUTION
        self.weight = Parameter(
            init.kaiming_uniform(in_features, out_features, device=device, dtype=dtype)
        )
        self.bias = None
        if bias:
            self.bias = Parameter(
                init.kaiming_uniform(
                    out_features, 1, device=device, dtype=dtype
                ).reshape((1, out_features))
            )
        ### END SOLUTION

    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        out = X @ self.weight
        if self.bias is not None:
            out += self.bias.broadcast_to(out.shape)
        return out
        ### END SOLUTION


class Flatten(Module):
    def forward(self, X):
        ### BEGIN SOLUTION
        return X.reshape((X.shape[0], np.prod(X.shape[1:])))
        ### END SOLUTION


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        return ops.relu(x)
        ### END SOLUTION


class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        for f in self.modules:
            x = f(x)
        return x
        ### END SOLUTION


class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor):
        ### BEGIN SOLUTION
        y_one_hot = init.one_hot(
            logits.shape[1], y, device=logits.device, dtype=logits.dtype
        )
        return (
            ops.logsumexp(logits, axes=(1,)).sum() - ops.summation(logits * y_one_hot)
        ) / np.array(logits.shape[0], dtype=logits.dtype)
        ### END SOLUTION


class BatchNorm1d(Module):
    def __init__(self, dim, eps=1e-5, momentum=0.1, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        ### BEGIN SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        self.running_mean = init.zeros(dim, device=device, dtype=dtype)
        self.running_var = init.ones(dim, device=device, dtype=dtype)
        ### END SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        shp = (1, self.dim)
        if self.training:
            mu = x.sum(axes=(0,)) / x.shape[0]
            var = ((x - mu.reshape(shp).broadcast_to(x.shape)) ** 2).sum(
                axes=(0,)
            ) / x.shape[0]
            std_dev = ((var + self.eps) ** 0.5).reshape(shp).broadcast_to(x.shape)

            self.running_mean.data = (
                1 - self.momentum
            ) * self.running_mean.data + self.momentum * mu.data
            self.running_var.data = (
                1 - self.momentum
            ) * self.running_var.data + self.momentum * var.data

            mu = mu.reshape(shp).broadcast_to(x.shape)

        else:
            mu = self.running_mean.reshape(shp).broadcast_to(x.shape)
            std_dev = (
                ((self.running_var + self.eps) ** 0.5)
                .reshape(shp)
                .broadcast_to(x.shape)
            )

        w = self.weight.reshape(shp).broadcast_to(x.shape)
        b = self.bias.reshape(shp).broadcast_to(x.shape)

        return w * (x - mu) / std_dev + b
        ### END SOLUTION


class LayerNorm1d(Module):
    def __init__(self, dim, eps=1e-5, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        ### BEGIN SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        ### END SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        mu = (
            (x.sum(axes=(1,)) / x.shape[1])
            .reshape((x.shape[0], 1))
            .broadcast_to(x.shape)
        )
        var = ((x - mu) ** 2).sum(axes=(1,)) / x.shape[1]
        std_dev = (
            ((var + self.eps) ** 0.5).reshape((x.shape[0], 1)).broadcast_to(x.shape)
        )

        w = self.weight.reshape((1, self.dim)).broadcast_to(x.shape)
        b = self.bias.reshape((1, self.dim)).broadcast_to(x.shape)

        return w * (x - mu) / std_dev + b
        ### END SOLUTION


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        if not self.training:
            return x

        mask = init.randb(*x.shape, p=1 - self.p, device=x.device, dtype=x.dtype)
        return (x * mask) / (1 - self.p)
        ### END SOLUTION


class Residual(Module):
    def __init__(self, fn: Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN SOLUTION
        return self.fn(x) + x
        ### END SOLUTION
