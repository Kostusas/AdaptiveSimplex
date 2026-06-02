from __future__ import annotations

from ._version import __version__, __version_tuple__

try:
    from ._native import (
        ChargeOptions,
        ChargeResult,
        DensityComponents,
        DensityOptions,
        DensityResult,
        Geometry,
        TightBindingAdaptiveSimplex,
        TightBindingProvider,
    )

    NATIVE_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when extension is unavailable
    ChargeOptions = None
    ChargeResult = None
    DensityComponents = None
    DensityOptions = None
    DensityResult = None
    Geometry = None
    TightBindingAdaptiveSimplex = None
    TightBindingProvider = None
    NATIVE_AVAILABLE = False

__all__ = [
    "ChargeOptions",
    "ChargeResult",
    "DensityComponents",
    "DensityOptions",
    "DensityResult",
    "Geometry",
    "NATIVE_AVAILABLE",
    "TightBindingAdaptiveSimplex",
    "TightBindingProvider",
    "__version__",
    "__version_tuple__",
]
