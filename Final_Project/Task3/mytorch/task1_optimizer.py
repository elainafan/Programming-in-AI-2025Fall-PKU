from .task1_operators import *
import numpy as np


class Optimizer:

    def __init__(self, params):
        self.params = params

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        raise NotImplementedError()


class SGD(Optimizer):

    def __init__(self, params, lr=0.1, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = {}  # param -> velocity

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            # Get gradient data
            # p.grad is a Tensor, we need its value
            grad = p.grad.cached_data

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.cached_data

            if self.momentum != 0:
                if p not in self.velocities:
                    self.velocities[p] = (
                        np.zeros_like(grad)
                        if isinstance(grad, np.ndarray)
                        else grad * 0.0
                    )

                v = self.velocities[p]

                # Check type
                if isinstance(v, np.ndarray):
                    v = self.momentum * v + grad
                else:
                    # mytensor
                    v = v * self.momentum + grad

                self.velocities[p] = v
                update = v
            else:
                update = grad

            if isinstance(p.cached_data, np.ndarray):
                p.cached_data -= self.lr * update
            else:
                p.cached_data = p.cached_data - update * self.lr


class Adam(Optimizer):

    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state = {}  # param -> {'t': 0, 'm': ..., 'v': ...}

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue

            grad = p.grad.cached_data

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.cached_data

            if p not in self.state:
                # Initialize state
                if isinstance(grad, np.ndarray):
                    self.state[p] = {
                        "t": 0,
                        "m": np.zeros_like(grad),
                        "v": np.zeros_like(grad),
                    }
                else:
                    self.state[p] = {"t": 0, "m": grad * 0.0, "v": grad * 0.0}

            state = self.state[p]
            state["t"] += 1
            t = state["t"]

            # Update m and v
            # m = beta1 * m + (1 - beta1) * grad
            state["m"] = state["m"] * self.beta1 + grad * (1 - self.beta1)
            # v = beta2 * v + (1 - beta2) * grad^2
            state["v"] = state["v"] * self.beta2 + (grad * grad) * (1 - self.beta2)

            # Bias correction
            if isinstance(state["m"], np.ndarray):
                m_hat = state["m"] / (1 - self.beta1**t)
                v_hat = state["v"] / (1 - self.beta2**t)
            else:
                # mytensor does not implement __truediv__ with scalar
                m_hat = state["m"] * (1 / (1 - self.beta1**t))
                v_hat = state["v"] * (1 / (1 - self.beta2**t))

            # Update parameters
            if isinstance(p.cached_data, np.ndarray):
                update = m_hat / (np.sqrt(v_hat) + self.eps)
                p.cached_data -= self.lr * update
            else:
                # mytensor
                denom = v_hat.sqrt() + self.eps
                update = m_hat / denom
                p.cached_data = p.cached_data - update * self.lr
