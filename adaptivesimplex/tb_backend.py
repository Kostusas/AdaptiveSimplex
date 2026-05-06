from __future__ import annotations

import numpy as np

from .tb_ops import _tb_type

try:
    from ._native import TightBindingModel, VertexCache
except ImportError:  # pragma: no cover - exercised when the extension is unavailable
    TightBindingModel = None
    VertexCache = None


def tb_to_tight_binding_model(tb: _tb_type):
    if TightBindingModel is None:  # pragma: no cover - extension is required
        raise ImportError("adaptivesimplex._native is not available")

    keys = np.asarray(list(tb.keys()), dtype=np.int64, order="C")
    matrices = np.asarray(list(tb.values()), dtype=np.complex128, order="C")
    return TightBindingModel(keys, matrices)


def tb_to_vertex_cache(tb: _tb_type, tol: float = 1e-14):
    if VertexCache is None:  # pragma: no cover - extension is required
        raise ImportError("adaptivesimplex._native is not available")

    return VertexCache(tb_to_tight_binding_model(tb), float(tol))
