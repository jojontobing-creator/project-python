"""MLP parameter optimizers (SGD, Momentum, Adam)."""
from typing import List, Tuple
import numpy as np


class MLPOptimizer:
    def __init__(
        self,
        optimizer_name: str = "sgd",
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.name = (optimizer_name or "sgd").lower().strip()
        self.lr = float(learning_rate)
        self.momentum = float(momentum)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.vw: List[np.ndarray] = []
        self.vb: List[np.ndarray] = []
        self.mw: List[np.ndarray] = []
        self.mb: List[np.ndarray] = []

    def step(
        self,
        weights: List[np.ndarray],
        biases: List[np.ndarray],
        grad_w: List[np.ndarray],
        grad_b: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        if not self.vw:
            self.vw = [np.zeros_like(w) for w in weights]
            self.vb = [np.zeros_like(b) for b in biases]
            self.mw = [np.zeros_like(w) for w in weights]
            self.mb = [np.zeros_like(b) for b in biases]

        self.t += 1
        new_w: List[np.ndarray] = []
        new_b: List[np.ndarray] = []

        for idx, (w, b, gw, gb) in enumerate(zip(weights, biases, grad_w, grad_b)):
            if self.name == "momentum":
                self.vw[idx] = self.momentum * self.vw[idx] - self.lr * gw
                self.vb[idx] = self.momentum * self.vb[idx] - self.lr * gb
                new_w.append(w + self.vw[idx])
                new_b.append(b + self.vb[idx])
            elif self.name == "adam":
                self.mw[idx] = self.beta1 * self.mw[idx] + (1.0 - self.beta1) * gw
                self.mb[idx] = self.beta1 * self.mb[idx] + (1.0 - self.beta1) * gb
                self.vw[idx] = self.beta2 * self.vw[idx] + (1.0 - self.beta2) * (gw ** 2)
                self.vb[idx] = self.beta2 * self.vb[idx] + (1.0 - self.beta2) * (gb ** 2)
                mw_hat = self.mw[idx] / (1.0 - self.beta1 ** self.t)
                mb_hat = self.mb[idx] / (1.0 - self.beta1 ** self.t)
                vw_hat = self.vw[idx] / (1.0 - self.beta2 ** self.t)
                vb_hat = self.vb[idx] / (1.0 - self.beta2 ** self.t)
                new_w.append(w - self.lr * mw_hat / (np.sqrt(vw_hat) + self.eps))
                new_b.append(b - self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps))
            else:
                # Standard SGD: theta_new = theta_old - lr * grad
                new_w.append(w - self.lr * gw)
                new_b.append(b - self.lr * gb)
        return new_w, new_b
