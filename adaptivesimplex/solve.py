from __future__ import annotations

import numpy as np

from .results import DensityIntegrationInfo, FixedFillingInfo
from .tb_ops import _tb_type

from .backend import (
    AdaptiveIntegrator,
    _GEOM_TOL,
    build_charge_options,
    build_density_options,
    build_extension_runtime,
    raise_normalized_runtime_error,
)


def full_density_components(
    keys: list[tuple[int, ...]],
    *,
    size: int,
) -> list[tuple[int, int, tuple[int, ...]]]:
    grid = np.arange(int(size), dtype=np.int64)
    rows, cols = np.meshgrid(grid, grid, indexing="ij")
    components = []
    for key in keys:
        normalized_key = tuple(int(part) for part in key)
        components.extend(
            (int(row), int(col), normalized_key)
            for row, col in zip(rows.reshape(-1), cols.reshape(-1), strict=True)
        )
    return components


class _PreparedDensityComponents:
    def __init__(
        self,
        *,
        size: int,
        keys: list[tuple[int, ...]],
        rows: np.ndarray,
        cols: np.ndarray,
        key_indices: np.ndarray,
    ):
        self.size = int(size)
        self.keys = tuple(keys)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.cols = np.asarray(cols, dtype=np.int64)
        self.key_indices = np.asarray(key_indices, dtype=np.int64)

    @property
    def value_count(self) -> int:
        return int(self.rows.size)

    @property
    def pair_count(self) -> int:
        if self.rows.size == 0:
            return 0
        return int(np.unique(np.stack([self.rows, self.cols], axis=1), axis=0).shape[0])

    def values_to_tb(self, values: np.ndarray) -> _tb_type:
        values = np.asarray(values)
        rho = {
            key: np.zeros((self.size, self.size), dtype=complex) for key in self.keys
        }
        for index, value in enumerate(values):
            key = self.keys[int(self.key_indices[index])]
            rho[key][int(self.rows[index]), int(self.cols[index])] = value
        return rho

    def values_and_errors_to_tb(
        self,
        values: np.ndarray,
        errors: np.ndarray,
    ) -> tuple[_tb_type, _tb_type]:
        values = np.asarray(values)
        errors = np.asarray(errors)
        rho = self.values_to_tb(values)
        error_dtype = errors.dtype if errors.size else float
        rho_error = {
            key: np.zeros((self.size, self.size), dtype=error_dtype)
            for key in self.keys
        }
        for index, error in enumerate(errors):
            key = self.keys[int(self.key_indices[index])]
            rho_error[key][int(self.rows[index]), int(self.cols[index])] = error
        return rho, rho_error


def _prepare_density_components(
    h: _tb_type,
    keys: list[tuple[int, ...]],
    density_components,
) -> _PreparedDensityComponents:
    if density_components is None:
        raise ValueError("density_components must be provided for AdaptiveSimplex density integration")

    size = int(next(iter(h.values())).shape[0])
    normalized_keys = [tuple(int(part) for part in key) for key in keys]
    if not normalized_keys:
        raise ValueError("keys must be non-empty")
    if len(set(normalized_keys)) != len(normalized_keys):
        raise ValueError("keys must be unique")
    ndim = len(normalized_keys[0])
    if any(len(key) != ndim for key in normalized_keys):
        raise ValueError("All keys must have the same dimension")
    key_index_by_key = {key: index for index, key in enumerate(normalized_keys)}

    rows = []
    cols = []
    key_indices = []
    seen = set()
    for component in density_components:
        if len(component) != 3:
            raise ValueError("density components must be (row, col, key) triples")
        row, col, key = component
        row = int(row)
        col = int(col)
        key = tuple(int(part) for part in key)
        if len(key) != ndim:
            raise ValueError("density component key dimension does not match keys")
        if key not in key_index_by_key:
            raise ValueError(f"density component key {key!r} is not in keys")
        if row < 0 or col < 0 or row >= size or col >= size:
            raise ValueError("density component row/column out of bounds")
        dedupe_key = (row, col, key)
        if dedupe_key in seen:
            raise ValueError(f"duplicate density component {dedupe_key!r}")
        seen.add(dedupe_key)
        rows.append(row)
        cols.append(col)
        key_indices.append(key_index_by_key[key])

    return _PreparedDensityComponents(
        size=size,
        keys=normalized_keys,
        rows=np.asarray(rows, dtype=np.int64),
        cols=np.asarray(cols, dtype=np.int64),
        key_indices=np.asarray(key_indices, dtype=np.int64),
    )


def _density_integration_info(*, result, spectral_cache) -> DensityIntegrationInfo:
    return DensityIntegrationInfo(
        n_kernel_evals=int(spectral_cache.n_kernel_evals),
        unique_evals=int(spectral_cache.n_kernel_evals),
        n_evaluator_evals=int(result.evaluator_evals),
        n_cached_nodes=int(spectral_cache.size),
        n_leaves=int(result.n_leaves),
        n_leaf_nodes=int(result.n_leaf_nodes),
        subdivisions=int(result.subdivisions),
        error_estimate_available=bool(
            getattr(result, "error_estimate_available", True)
        ),
    )


def _fixed_filling_info(
    *,
    charge_result,
    density_result,
    spectral_cache,
    charge_kernel_evals: int,
    density_kernel_evals: int,
    charge_tol: float,
    density_atol: float,
    density_rtol: float,
) -> FixedFillingInfo:
    return FixedFillingInfo(
        mu=float(charge_result.mu),
        charge=float(charge_result.charge),
        charge_error=float(charge_result.charge_error),
        dcharge_dmu=float(charge_result.dcharge_dmu),
        root_iterations=int(charge_result.root_iterations),
        charge_integration_calls=int(charge_result.charge_integration_calls),
        density_integration_calls=1,
        charge_n_kernel_evals=int(charge_kernel_evals),
        density_n_kernel_evals=int(density_kernel_evals),
        n_kernel_evals=int(spectral_cache.n_kernel_evals),
        unique_evals=int(spectral_cache.n_kernel_evals),
        charge_n_evaluator_evals=int(charge_result.evaluator_evals),
        density_n_evaluator_evals=int(density_result.evaluator_evals),
        n_evaluator_evals=int(
            charge_result.evaluator_evals + density_result.evaluator_evals
        ),
        n_cached_nodes=int(spectral_cache.size),
        n_leaves=int(density_result.n_leaves),
        n_leaf_nodes=int(density_result.n_leaf_nodes),
        subdivisions=int(charge_result.subdivisions + density_result.subdivisions),
        charge_integral_atol=float(charge_tol),
        density_atol=float(density_atol),
        density_rtol=float(density_rtol),
        error_estimate_available=bool(
            getattr(charge_result, "error_estimate_available", True)
            and getattr(density_result, "error_estimate_available", True)
        ),
    )


def _nan_density_error_like(rho: _tb_type) -> _tb_type:
    return {
        key: np.full(matrix.shape, np.nan, dtype=float) for key, matrix in rho.items()
    }


def density_matrix_zero_temp(
    h: _tb_type,
    *,
    filling: float,
    keys: list[tuple[int, ...]],
    density_components,
    charge_tol: float,
    density_atol: float,
    density_rtol: float,
    mu_guess: float,
    mu_xtol: float,
    max_mu_iterations: int | None,
    max_subdivisions: int | None = None,
    refinement_depth: int = 0,
):
    if max_subdivisions == 0:
        from .root_mesh import root_mesh_fixed_filling_zero_temp

        return root_mesh_fixed_filling_zero_temp(
            h,
            filling=filling,
            keys=keys,
            density_components=density_components,
            charge_tol=charge_tol,
            density_atol=density_atol,
            density_rtol=density_rtol,
            mu_guess=mu_guess,
            mu_xtol=mu_xtol,
            max_mu_iterations=max_mu_iterations,
        )

    geometry, vertex_cache, preview_depth = build_extension_runtime(
        h,
        refinement_depth=refinement_depth,
    )
    density_components = _prepare_density_components(
        h,
        keys,
        density_components,
    )
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(density_components.keys, dtype=np.float64)),
        np.ascontiguousarray(density_components.rows),
        np.ascontiguousarray(density_components.cols),
        np.ascontiguousarray(density_components.key_indices),
        preview_depth,
        tol=float(_GEOM_TOL),
    )

    try:
        charge_result = integrator.solve_mu_and_refine(
            float(filling),
            build_charge_options(
                mu_guess=mu_guess,
                charge_tol=charge_tol,
                mu_xtol=mu_xtol,
                max_mu_iterations=max_mu_iterations,
                max_subdivisions=max_subdivisions,
            ),
        )
    except RuntimeError as exc:
        raise_normalized_runtime_error(exc)

    charge_kernel_evals = int(vertex_cache.n_kernel_evals)
    try:
        density_result = integrator.integrate_density(
            float(charge_result.mu),
            build_density_options(
                density_atol=density_atol,
                density_rtol=density_rtol,
                max_subdivisions=max_subdivisions,
                consumed_subdivisions=int(charge_result.subdivisions),
            ),
        )
    except RuntimeError as exc:
        raise_normalized_runtime_error(exc)

    density_kernel_evals = int(vertex_cache.n_kernel_evals) - charge_kernel_evals
    rho, error = density_components.values_and_errors_to_tb(
        np.asarray(density_result.estimate_array(), dtype=complex),
        np.asarray(density_result.error_vector_array(), dtype=float),
    )
    info = _fixed_filling_info(
        charge_result=charge_result,
        density_result=density_result,
        spectral_cache=vertex_cache,
        charge_kernel_evals=charge_kernel_evals,
        density_kernel_evals=density_kernel_evals,
        charge_tol=charge_tol,
        density_atol=density_atol,
        density_rtol=density_rtol,
    )
    return rho, error, float(charge_result.mu), info


def density_matrix_at_mu_zero_temp(
    h: _tb_type,
    *,
    mu: float,
    keys: list[tuple[int, ...]],
    density_components,
    density_atol: float,
    density_rtol: float,
    max_subdivisions: int | None = None,
    refinement_depth: int = 0,
):
    if max_subdivisions == 0:
        from .root_mesh import root_mesh_density_at_mu_zero_temp

        return root_mesh_density_at_mu_zero_temp(
            h,
            mu=mu,
            keys=keys,
            density_components=density_components,
        )

    geometry, vertex_cache, preview_depth = build_extension_runtime(
        h,
        refinement_depth=refinement_depth,
    )
    density_components = _prepare_density_components(
        h,
        keys,
        density_components,
    )
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(density_components.keys, dtype=np.float64)),
        np.ascontiguousarray(density_components.rows),
        np.ascontiguousarray(density_components.cols),
        np.ascontiguousarray(density_components.key_indices),
        preview_depth,
        tol=float(_GEOM_TOL),
    )
    try:
        density_result = integrator.integrate_density(
            float(mu),
            build_density_options(
                density_atol=density_atol,
                density_rtol=density_rtol,
                max_subdivisions=max_subdivisions,
            ),
        )
    except RuntimeError as exc:
        raise_normalized_runtime_error(exc)

    rho, error = density_components.values_and_errors_to_tb(
        np.asarray(density_result.estimate_array(), dtype=complex),
        np.asarray(density_result.error_vector_array(), dtype=float),
    )
    info = _density_integration_info(result=density_result, spectral_cache=vertex_cache)
    return rho, error, info
