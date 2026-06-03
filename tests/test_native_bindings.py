from __future__ import annotations

import numpy as np
import pytest

from adaptivesimplex import (
    ChargeOptions,
    DensityComponents,
    DensityOptions,
    Geometry,
    NATIVE_AVAILABLE,
    TightBindingAdaptiveSimplex,
    TightBindingProvider,
)


requires_native = pytest.mark.skipif(
    not NATIVE_AVAILABLE,
    reason="compiled native extension is unavailable",
)


def dimerized_chain_arrays(delta: float = 0.2):
    onsite = np.array([[delta, 0.0], [0.0, -delta]], dtype=np.complex128)
    hopping = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    tb = {
        (0,): onsite + hopping + hopping.T.conj(),
        (1,): hopping,
        (-1,): hopping.T.conj(),
    }
    keys = np.asarray(list(tb.keys()), dtype=np.int64)
    matrices = np.asarray(list(tb.values()), dtype=np.complex128)
    return keys, matrices


def qiwuzhang_arrays(m: float = 1.3):
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    tb = {
        (0, 0): m * sz,
        (1, 0): 0.5 * sz - 0.5j * sx,
        (-1, 0): 0.5 * sz + 0.5j * sx,
        (0, 1): 0.5 * sz - 0.5j * sy,
        (0, -1): 0.5 * sz + 0.5j * sy,
    }
    keys = np.asarray(list(tb.keys()), dtype=np.int64)
    matrices = np.asarray(list(tb.values()), dtype=np.complex128)
    return keys, matrices


@requires_native
def test_geometry_binding_refines_initial_mesh():
    geometry = Geometry(2, 1)
    assert geometry.ndim == 2
    assert geometry.n_active == 8
    refined_count, simplex_ids = geometry.refine(np.asarray([0], dtype=np.int64), 1)
    assert refined_count == 1
    assert geometry.n_active == 9
    assert simplex_ids.shape == (2,)


@requires_native
def test_tight_binding_provider_constructs_from_arrays():
    keys, matrices = dimerized_chain_arrays()
    provider = TightBindingProvider(keys, matrices)
    assert provider.ndim == 1
    assert provider.ndof == 2
    assert provider.nterms == 3
    assert provider.spectral_bound() > 0.0


@requires_native
def test_tight_binding_adaptive_simplex_solves_charge():
    keys, matrices = dimerized_chain_arrays()
    solver = TightBindingAdaptiveSimplex(keys, matrices)
    options = ChargeOptions()
    options.mu_guess = 0.0
    options.charge_tol = 5e-2
    options.filling_tol = 5e-2
    options.mu_xtol = 1e-5
    options.max_mu_iterations = 32
    options.max_refinements = 128
    options.preview_depth = 1

    result = solver.solve_charge(1.0, options)

    assert result.converged
    assert np.isfinite(result.mu)
    assert abs(result.charge - 1.0) <= options.filling_tol
    assert result.n_active_simplices > 0
    assert solver.cache_size > 0


@requires_native
def test_density_components_and_density_integration():
    tb_keys, matrices = qiwuzhang_arrays()
    solver = TightBindingAdaptiveSimplex(tb_keys, matrices)
    density_keys = np.asarray([(0, 0), (1, 0), (0, 1)], dtype=np.float64)
    rows = np.asarray([0, 1, 0, 1], dtype=np.int64)
    cols = np.asarray([0, 1, 0, 1], dtype=np.int64)
    key_indices = np.asarray([0, 0, 1, 2], dtype=np.int64)
    components = DensityComponents(2, density_keys, rows, cols, key_indices)

    options = DensityOptions()
    options.density_atol = 1e-1
    options.max_refinements = 64
    options.preview_depth = 1
    result = solver.integrate_density(0.0, components, options)

    estimate = np.asarray(result.estimate_array())
    errors = np.asarray(result.error_vector_array())
    assert result.converged
    assert components.component_count == 4
    assert components.pair_count == 2
    assert estimate.shape == (4,)
    assert errors.shape == (4,)
    assert np.all(np.isfinite(estimate))
    assert np.all(np.isfinite(errors))
    assert result.error_scalar == pytest.approx(float(np.max(errors)))
