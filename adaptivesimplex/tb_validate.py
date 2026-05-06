from __future__ import annotations

import numpy as np

from .tb_ops import _tb_type, to_dense


def matrix_array(value) -> np.ndarray:
    return to_dense(value)


def matrix_allclose(lhs, rhs, *, atol: float = 1e-8) -> bool:
    return np.allclose(matrix_array(lhs), matrix_array(rhs), atol=atol, rtol=0.0)


def tb_dimension(tb: _tb_type) -> int:
    try:
        return len(next(iter(tb)))
    except StopIteration as exc:
        raise ValueError("Tight-binding dictionaries must be non-empty") from exc


def tb_orbital_count(tb: _tb_type) -> int:
    matrix = matrix_array(next(iter(tb.values())))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Tight-binding values must be square matrices")
    return int(matrix.shape[0])


def zero_key(ndim: int) -> tuple[int, ...]:
    return tuple(np.zeros((ndim,), dtype=int))
