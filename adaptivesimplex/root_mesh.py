from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .filling import mu_bracket
from .fixed_filling import solve_fixed_filling_root
from .tb_ops import _tb_type

from .backend import AdaptiveIntegrator, _GEOM_TOL, build_extension_runtime
from .solve import (
    _prepare_density_components,
    _density_integration_info,
    _fixed_filling_info,
    _nan_density_error_like,
)


def _coarse_density_summary(
    *,
    hamiltonian: _tb_type,
    geometry,
    vertex_cache,
    keys: list[tuple[int, ...]],
    density_components,
    mu: float,
):
    density_components = _prepare_density_components(
        hamiltonian,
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
        1,
        tol=float(_GEOM_TOL),
    )
    estimate, _owner_ids, _owner_estimates, evaluator_evals = integrator.evaluate_density(
        float(mu),
        0,
    )
    estimate = np.asarray(estimate, dtype=complex)
    zero_error = np.zeros(estimate.shape, dtype=float)
    rho, _ = density_components.values_and_errors_to_tb(estimate, zero_error)
    return rho, _nan_density_error_like(rho), int(evaluator_evals)


def root_mesh_density_at_mu_zero_temp(
    h: _tb_type,
    *,
    mu: float,
    keys: list[tuple[int, ...]],
    density_components,
):
    geometry, vertex_cache, _preview_depth = build_extension_runtime(h)
    rho, error, evaluator_evals = _coarse_density_summary(
        hamiltonian=h,
        geometry=geometry,
        vertex_cache=vertex_cache,
        keys=keys,
        density_components=density_components,
        mu=mu,
    )
    result = SimpleNamespace(
        evaluator_evals=evaluator_evals,
        subdivisions=0,
        n_leaves=int(geometry.n_active),
        n_leaf_nodes=int(geometry.n_leaf_vertices),
        error_estimate_available=False,
    )
    info = _density_integration_info(result=result, spectral_cache=vertex_cache)
    return rho, error, info


def root_mesh_fixed_filling_zero_temp(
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
):
    geometry, vertex_cache, preview_depth = build_extension_runtime(h)
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray([(0,) * len(keys[0])], dtype=np.float64)),
        np.ascontiguousarray(np.empty(0, dtype=np.int64)),
        np.ascontiguousarray(np.empty(0, dtype=np.int64)),
        np.ascontiguousarray(np.empty(0, dtype=np.int64)),
        preview_depth,
        tol=float(_GEOM_TOL),
    )
    charge_integration_calls = 0
    charge_evaluator_evals = 0

    def evaluate_charge(mu: float) -> tuple[float, float, float]:
        nonlocal charge_integration_calls, charge_evaluator_evals
        (
            charge,
            derivative,
            derivative_exact,
            _owner_ids,
            _owner_charges,
            evaluator_evals,
        ) = integrator.evaluate_charge(float(mu), 0)
        charge_integration_calls += 1
        charge_evaluator_evals += int(evaluator_evals)
        resolved_derivative = (
            float(derivative)
            if bool(derivative_exact) and np.isfinite(derivative)
            else float("nan")
        )
        return float(charge), 0.0, resolved_derivative

    root = solve_fixed_filling_root(
        evaluate_charge=evaluate_charge,
        mu_bracket=lambda: mu_bracket(h, 0.0),
        filling=filling,
        mu_guess=mu_guess,
        filling_tol=charge_tol,
        mu_tol=mu_xtol,
        max_mu_iterations=max_mu_iterations,
    )

    charge_kernel_evals = int(vertex_cache.n_kernel_evals)
    rho, error, density_evaluator_evals = _coarse_density_summary(
        hamiltonian=h,
        geometry=geometry,
        vertex_cache=vertex_cache,
        keys=keys,
        density_components=density_components,
        mu=root.mu,
    )
    density_kernel_evals = int(vertex_cache.n_kernel_evals) - charge_kernel_evals

    charge_result = SimpleNamespace(
        mu=root.mu,
        charge=root.charge,
        charge_error=float("nan"),
        dcharge_dmu=float("nan") if root.derivative is None else root.derivative,
        root_iterations=root.root_iterations,
        charge_integration_calls=int(charge_integration_calls),
        evaluator_evals=int(charge_evaluator_evals),
        subdivisions=0,
        error_estimate_available=False,
    )
    density_result = SimpleNamespace(
        evaluator_evals=int(density_evaluator_evals),
        subdivisions=0,
        n_leaves=int(geometry.n_active),
        n_leaf_nodes=int(geometry.n_leaf_vertices),
        error_estimate_available=False,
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
    return rho, error, root.mu, info
