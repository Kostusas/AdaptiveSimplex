import numpy as np
import pytest

from adaptivesimplex import (
    Geometry,
    NATIVE_AVAILABLE,
    density_matrix_at_mu_zero_temp,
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
        density_atol=1e-4,
        density_rtol=0.0,
        max_subdivisions=0,
    )

    assert set(rho) == {(0, 0), (1, 0), (0, 1)}
    assert set(error) == {(0, 0), (1, 0), (0, 1)}
    assert info.error_estimate_available is False
    assert info.subdivisions == 0
