"""Numeric precision and formatting helpers for step-by-step calculation traces."""
from typing import Iterable, List
import numpy as np


def round_val(val: float, precision: int = 4) -> float:
    return round(float(val), precision)


def fmt_num(val: float, precision: int = 4) -> str:
    v = round(float(val), precision)
    if abs(v) < 10 ** (-precision):
        v = 0.0
    text = f"{v:.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
        if "." not in text and precision <= 2:
            return f"{v:.{precision}f}"
    return f"{v:.{precision}f}" if abs(v) != int(v) or precision <= 2 else str(int(v))


def fmt_term(x: float, w: float, precision: int = 4) -> str:
    return f"({fmt_num(x, precision)} × {fmt_num(w, precision)})"


def fmt_weighted_sum(inputs: Iterable[float], weights: Iterable[float], bias: float, precision: int = 4) -> str:
    terms = [f"{fmt_num(w, precision)}({fmt_num(x, precision)})" for x, w in zip(inputs, weights)]
    sign = "+" if bias >= 0 else "-"
    return " + ".join(terms) + f" {sign} {fmt_num(abs(bias), precision)}"


def round_array(arr: np.ndarray, precision: int = 4) -> List:
    return np.round(np.asarray(arr, dtype=float), precision).tolist()
