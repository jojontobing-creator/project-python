"""Activation functions and their derivatives for all JST methods."""
import numpy as np


def step(z: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    return np.where(arr >= threshold, 1.0, 0.0)


def bipolar_step(z: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    return np.where(arr >= threshold, 1.0, -1.0)


def linear(z: np.ndarray) -> np.ndarray:
    return np.asarray(z, dtype=float)


def sigmoid(z: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(z, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-arr))


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(np.asarray(z, dtype=float))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.asarray(z, dtype=float))


def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    return np.where(arr >= 0.0, arr, alpha * arr)


def softmax(z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    if arr.ndim == 1:
        shifted = arr - np.max(arr)
        exps = np.exp(shifted)
        return exps / np.sum(exps)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def activate(z: np.ndarray, name: str = "sigmoid", threshold: float = 0.0) -> np.ndarray:
    fn = name.lower().strip()
    if fn == "step":
        return step(z, threshold=threshold)
    if fn in {"bipolar", "bipolar_step"}:
        return bipolar_step(z, threshold=threshold)
    if fn == "linear":
        return linear(z)
    if fn == "sigmoid":
        return sigmoid(z)
    if fn == "tanh":
        return tanh(z)
    if fn == "relu":
        return relu(z)
    if fn == "leaky_relu":
        return leaky_relu(z)
    if fn == "softmax":
        return softmax(z)
    raise ValueError(f"Fungsi aktivasi tidak dikenal: {name}")


def derivative_from_output(a: np.ndarray, z: np.ndarray, name: str = "sigmoid") -> np.ndarray:
    fn = name.lower().strip()
    if fn == "sigmoid":
        return a * (1.0 - a)
    if fn == "tanh":
        return 1.0 - a ** 2
    if fn == "relu":
        return np.where(np.asarray(z, dtype=float) > 0.0, 1.0, 0.0)
    if fn == "leaky_relu":
        return np.where(np.asarray(z, dtype=float) > 0.0, 1.0, 0.01)
    if fn in {"linear", "softmax"}:
        return np.ones_like(a, dtype=float)
    raise ValueError(f"Turunan aktivasi tidak tersedia untuk: {name}")
