import numpy as np
import pytest

from adaptivesimplex.backend import (
    _GEOM_TOL,
    AdaptiveIntegrator,
    build_charge_options,
    build_density_options,
    build_extension_runtime,
)
from adaptivesimplex.solve import _prepare_density_components
from adaptivesimplex import (
    Geometry,
    NATIVE_AVAILABLE,
    density_matrix_at_mu_zero_temp,
    density_matrix_zero_temp,
    full_density_components,
    tb_to_tight_binding_model,
)

from .helpers import qiwuzhang


requires_native = pytest.mark.skipif(
    not NATIVE_AVAILABLE,
    reason="compiled native extension is unavailable",
)


@requires_native
def test_compiled_tight_binding_model_matches_python_fourier_evaluation():
    tb = qiwuzhang()
    compiled_model = tb_to_tight_binding_model(tb)
    points = np.array(
        [
            [0.0, 0.0],
            [0.3, -0.7],
            [-np.pi / 2.0, np.pi / 3.0],
        ],
        dtype=float,
    )

    expected = []
    for point in points:
        hk = sum(
            matrix * np.exp(-1j * np.dot(point, np.asarray(key, dtype=float)))
            for key, matrix in tb.items()
        )
        expected.append(hk)
    expected = np.asarray(expected)

    assert compiled_model.ndim == 2
    assert compiled_model.ndof == 2
    assert compiled_model.nterms == len(tb)
    assert np.allclose(compiled_model.evaluate_point(points[0]), expected[0])
    assert np.allclose(compiled_model.evaluate_many(points), expected)


@requires_native
@pytest.mark.parametrize(
    ("depth", "expected_descendants"),
    [
        (0, 2),
        (1, 4),
        (2, 8),
    ],
)
def test_geometry_refine_uses_power_of_two_descendants(depth, expected_descendants):
    geometry = Geometry.root(2)
    refinement = geometry.refine(np.array([0], dtype=np.int64), depth + 1)
    child_offsets = refinement[2]
    child_ids = refinement[3]

    assert child_offsets.tolist() == [0, expected_descendants]
    assert child_ids.shape == (expected_descendants,)


@requires_native
def test_root_mesh_density_path_reports_no_error_estimate():
    tb = qiwuzhang()
    rho, error, info = density_matrix_at_mu_zero_temp(
        tb,
        mu=0.0,
        keys=[(0, 0), (1, 0), (0, 1)],
        density_components=full_density_components(
            [(0, 0), (1, 0), (0, 1)],
            size=2,
        ),
        density_atol=1e-4,
        max_subdivisions=0,
    )

    assert set(rho) == {(0, 0), (1, 0), (0, 1)}
    assert set(error) == {(0, 0), (1, 0), (0, 1)}
    assert info.error_estimate_available is False
    assert info.subdivisions == 0


@requires_native
def test_selected_density_components_match_full_density_slice():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    full_components = full_density_components(keys, size=2)
    selected_components = [
        (0, 0, (0, 0)),
        (1, 1, (0, 0)),
        (0, 0, (1, 0)),
        (1, 1, (0, 1)),
    ]

    full_rho, _full_error, _full_info = density_matrix_at_mu_zero_temp(
        tb,
        mu=0.0,
        keys=keys,
        density_components=full_components,
        density_atol=1e-2,
        max_subdivisions=0,
    )
    selected_rho, _selected_error, _selected_info = density_matrix_at_mu_zero_temp(
        tb,
        mu=0.0,
        keys=keys,
        density_components=selected_components,
        density_atol=1e-2,
        max_subdivisions=0,
    )

    for row, col, key in selected_components:
        assert np.allclose(selected_rho[key][row, col], full_rho[key][row, col])


@requires_native
def test_density_error_vector_is_componentwise_accumulated():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    components = full_density_components(keys, size=2)
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        tb,
        refinement_depth=0,
    )
    prepared = _prepare_density_components(tb, keys, components)
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(prepared.keys, dtype=np.float64)),
        np.ascontiguousarray(prepared.rows),
        np.ascontiguousarray(prepared.cols),
        np.ascontiguousarray(prepared.key_indices),
        preview_depth,
        float(_GEOM_TOL),
    )

    result = integrator.integrate_density(
        0.0,
        build_density_options(
            density_atol=1e9,
            max_subdivisions=None,
        ),
    )
    errors = np.asarray(result.error_vector_array(), dtype=float)

    assert errors.shape == (len(components),)
    assert np.all(np.isfinite(errors))
    assert np.all(errors >= 0.0)
    assert result.error_scalar == pytest.approx(np.max(errors))
    assert np.max(errors) > 0.0
    assert not np.allclose(errors, errors[0])


@requires_native
def test_native_options_do_not_expose_bulk_theta():
    charge_options = build_charge_options(
        mu_guess=0.0,
        charge_tol=1e-3,
        filling_tol=1e-3,
        mu_xtol=1e-6,
        max_mu_iterations=None,
        max_subdivisions=None,
    )
    density_options = build_density_options(
        density_atol=1e-3,
        max_subdivisions=None,
    )

    assert not hasattr(charge_options, "charge_mesh_tol")
    assert not hasattr(charge_options, "bulk_theta")
    assert hasattr(charge_options, "filling_tol")
    assert not hasattr(density_options, "bulk_theta")


@requires_native
def test_charge_refinement_batches_signed_error_reduction():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    components = full_density_components(keys, size=2)
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        tb,
        refinement_depth=0,
    )
    prepared = _prepare_density_components(tb, keys, components)
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(prepared.keys, dtype=np.float64)),
        np.ascontiguousarray(prepared.rows),
        np.ascontiguousarray(prepared.cols),
        np.ascontiguousarray(prepared.key_indices),
        preview_depth,
        float(_GEOM_TOL),
    )
    integrator.set_trace_enabled(True)

    with pytest.raises(RuntimeError, match="did not converge"):
        integrator.solve_mu_and_refine(
            0.5,
            build_charge_options(
                mu_guess=0.0,
                charge_tol=1e-4,
                filling_tol=1e-4,
                mu_xtol=1e-8,
                max_mu_iterations=20,
                max_subdivisions=4,
            ),
        )

    refine_events = [
        dict(event)
        for event in integrator.trace_events()
        if dict(event)["stage"] == "charge_refine"
    ]
    assert refine_events
    assert any(event["selected"] > 1 for event in refine_events)


@requires_native
def test_charge_error_reports_converged_signed_indicator():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    components = full_density_components(keys, size=2)
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        tb,
        refinement_depth=0,
    )
    prepared = _prepare_density_components(tb, keys, components)
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(prepared.keys, dtype=np.float64)),
        np.ascontiguousarray(prepared.rows),
        np.ascontiguousarray(prepared.cols),
        np.ascontiguousarray(prepared.key_indices),
        preview_depth,
        float(_GEOM_TOL),
    )

    charge_tol = 1e-2
    filling_tol = 5e-2
    filling = 0.9
    result = integrator.solve_mu_and_refine(
        filling,
        build_charge_options(
            mu_guess=0.0,
            charge_tol=charge_tol,
            filling_tol=filling_tol,
            mu_xtol=1e-8,
            max_mu_iterations=None,
            max_subdivisions=None,
        ),
    )

    assert result.converged
    assert result.charge_error <= charge_tol
    assert abs(result.charge - filling) <= filling_tol


@requires_native
def test_filling_tol_controls_root_residual_independently_from_charge_tol():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    components = full_density_components(keys, size=2)
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        tb,
        refinement_depth=0,
    )
    prepared = _prepare_density_components(tb, keys, components)
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(prepared.keys, dtype=np.float64)),
        np.ascontiguousarray(prepared.rows),
        np.ascontiguousarray(prepared.cols),
        np.ascontiguousarray(prepared.key_indices),
        preview_depth,
        float(_GEOM_TOL),
    )

    charge_tol = 1e-1
    filling_tol = 1e-4
    filling = 0.9
    result = integrator.solve_mu_and_refine(
        filling,
        build_charge_options(
            mu_guess=0.0,
            charge_tol=charge_tol,
            filling_tol=filling_tol,
            mu_xtol=1e-8,
            max_mu_iterations=None,
            max_subdivisions=None,
        ),
    )

    assert result.converged
    assert result.charge_error <= charge_tol
    assert abs(result.charge - filling) <= filling_tol


@requires_native
def test_density_refinement_batches_top_error_simplices_per_step():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    components = full_density_components(keys, size=2)
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        tb,
        refinement_depth=0,
    )
    prepared = _prepare_density_components(tb, keys, components)
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(prepared.keys, dtype=np.float64)),
        np.ascontiguousarray(prepared.rows),
        np.ascontiguousarray(prepared.cols),
        np.ascontiguousarray(prepared.key_indices),
        preview_depth,
        float(_GEOM_TOL),
    )
    integrator.set_trace_enabled(True)

    with pytest.raises(RuntimeError, match="did not converge"):
        integrator.integrate_density(
            0.0,
            build_density_options(
                density_atol=0.0,
                max_subdivisions=2,
            ),
        )

    refine_events = [
        dict(event)
        for event in integrator.trace_events()
        if dict(event)["stage"] == "density_refine"
    ]
    assert refine_events
    assert any(event["selected"] > 1 for event in refine_events)
    assert all("marked" not in event for event in refine_events)
    assert not hasattr(integrator, "phase_cache_size")


@requires_native
def test_fixed_filling_selected_density_components_match_full_density_slice():
    tb = qiwuzhang()
    keys = [(0, 0), (1, 0), (0, 1)]
    full_components = full_density_components(keys, size=2)
    selected_components = [
        (0, 0, (0, 0)),
        (1, 1, (0, 0)),
        (0, 0, (1, 0)),
        (1, 1, (0, 1)),
    ]

    charge_tol = 1e-6
    filling_tol = 1e-6
    full_rho, _full_error, full_mu, full_info = density_matrix_zero_temp(
        tb,
        filling=1.0,
        keys=keys,
        density_components=full_components,
        charge_tol=charge_tol,
        filling_tol=filling_tol,
        density_atol=1e-2,
        mu_guess=0.0,
        mu_xtol=1e-8,
        max_mu_iterations=None,
        max_subdivisions=0,
    )
    selected_rho, _selected_error, selected_mu, _selected_info = density_matrix_zero_temp(
        tb,
        filling=1.0,
        keys=keys,
        density_components=selected_components,
        charge_tol=charge_tol,
        filling_tol=filling_tol,
        density_atol=1e-2,
        mu_guess=0.0,
        mu_xtol=1e-8,
        max_mu_iterations=None,
        max_subdivisions=0,
    )

    assert np.isclose(selected_mu, full_mu)
    assert full_info.charge_integral_atol == pytest.approx(charge_tol)
    assert full_info.filling_atol == pytest.approx(filling_tol)
    for row, col, key in selected_components:
        assert np.allclose(selected_rho[key][row, col], full_rho[key][row, col])


@requires_native
@pytest.mark.parametrize(
    ("components", "message"),
    [
        ([(0, 0, (0, 0)), (0, 0, (0, 0))], "duplicate"),
        ([(2, 0, (0, 0))], "out of bounds"),
        ([(0, 0, (0,))], "dimension"),
    ],
)
def test_density_components_validate_public_input(components, message):
    with pytest.raises(ValueError, match=message):
        density_matrix_at_mu_zero_temp(
            qiwuzhang(),
            mu=0.0,
            keys=[(0, 0), (1, 0), (0, 1)],
            density_components=components,
            density_atol=1e-2,
            max_subdivisions=0,
        )
