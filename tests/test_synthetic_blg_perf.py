from __future__ import annotations

import json
import math
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from adaptivesimplex import NATIVE_AVAILABLE
from adaptivesimplex.backend import (
    _GEOM_TOL,
    AdaptiveIntegrator,
    build_charge_options,
    build_density_options,
    build_extension_runtime,
)
from adaptivesimplex.solve import _prepare_density_components


requires_native = pytest.mark.skipif(
    not NATIVE_AVAILABLE,
    reason="compiled native extension is unavailable",
)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _rss_bytes_from_ru_maxrss(value: int) -> tuple[int, str]:
    if sys.platform == "darwin":
        return int(value), "bytes"
    return int(value) * 1024, "kilobytes"


def _idx(orbital: int, layer: int, sublattice: int) -> int:
    return 4 * orbital + 2 * layer + sublattice


def synthetic_blg_like_tb(ndof: int, *, seed: int = 1729) -> dict[tuple[int, int], np.ndarray]:
    if ndof % 4 != 0:
        raise ValueError("synthetic BLG-like ndof must be divisible by 4")

    rng = np.random.default_rng(seed)
    n_orbitals = ndof // 4

    def dense_noise(scale: float) -> np.ndarray:
        real = rng.standard_normal((ndof, ndof))
        imag = rng.standard_normal((ndof, ndof))
        return scale * (real + 1j * imag) / math.sqrt(float(ndof))

    onsite = np.zeros((ndof, ndof), dtype=complex)
    hop_x = np.zeros_like(onsite)
    hop_y = np.zeros_like(onsite)
    hop_xy = np.zeros_like(onsite)

    layer_bias = 0.035
    sublattice_mass = 0.015
    gamma0 = -0.18
    gamma1 = 0.055
    orbital_mix = 0.025

    for orbital in range(n_orbitals):
        for layer in range(2):
            for sublattice in range(2):
                onsite[_idx(orbital, layer, sublattice), _idx(orbital, layer, sublattice)] += (
                    (1.0 if layer == 0 else -1.0) * layer_bias
                    + (1.0 if sublattice == 0 else -1.0) * sublattice_mass
                    + 0.002 * (orbital - 0.5 * n_orbitals) / max(n_orbitals, 1)
                )

            a = _idx(orbital, layer, 0)
            b = _idx(orbital, layer, 1)
            onsite[a, b] += gamma0
            onsite[b, a] += gamma0
            hop_x[a, b] += 0.5 * gamma0
            hop_y[a, b] += -0.5j * gamma0

        b1 = _idx(orbital, 0, 1)
        a2 = _idx(orbital, 1, 0)
        onsite[b1, a2] += gamma1
        onsite[a2, b1] += gamma1

        if orbital + 1 < n_orbitals:
            for layer in range(2):
                for sublattice in range(2):
                    here = _idx(orbital, layer, sublattice)
                    nxt = _idx(orbital + 1, layer, sublattice)
                    onsite[here, nxt] += orbital_mix
                    onsite[nxt, here] += orbital_mix
                    hop_xy[here, nxt] += 0.5 * orbital_mix

    random_onsite = dense_noise(0.006)
    onsite += 0.5 * (random_onsite + random_onsite.conj().T)
    hop_x += dense_noise(0.004)
    hop_y += dense_noise(0.004)
    hop_xy += dense_noise(0.002)

    return {
        (0, 0): onsite,
        (1, 0): hop_x,
        (-1, 0): hop_x.conj().T,
        (0, 1): hop_y,
        (0, -1): hop_y.conj().T,
        (1, 1): hop_xy,
        (-1, -1): hop_xy.conj().T,
    }


def synthetic_density_components(
    ndof: int,
    keys: list[tuple[int, int]],
) -> list[tuple[int, int, tuple[int, int]]]:
    return [(index, index, key) for key in keys for index in range(ndof)]


def _run_perf_case() -> dict[str, object]:
    ndof = _env_int("ADAPTIVESIMPLEX_PERF_NDOF", 384, minimum=4)
    max_refinements = _env_int("ADAPTIVESIMPLEX_PERF_MAX_REFINEMENTS", 512, minimum=0)
    refinement_depth = _env_int("ADAPTIVESIMPLEX_PERF_REFINEMENT_DEPTH", 0, minimum=0)
    repeat_index = _env_int("ADAPTIVESIMPLEX_PERF_REPEAT_INDEX", 0, minimum=0)

    keys = [(0, 0), (1, 0), (0, 1)]
    hamiltonian = synthetic_blg_like_tb(ndof)
    density_components = synthetic_density_components(ndof, keys)

    build_t0 = perf_counter()
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        hamiltonian,
        refinement_depth=refinement_depth,
    )
    prepared = _prepare_density_components(hamiltonian, keys, density_components)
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
    build_s = perf_counter() - build_t0

    charge_tolerance = max(1.0, 0.05 * float(ndof))
    filling_tolerance = charge_tolerance
    density_tolerance = float(os.environ.get("ADAPTIVESIMPLEX_PERF_DENSITY_ATOL", "1e-3"))

    charge_t0 = perf_counter()
    charge_options = build_charge_options(
        mu_guess=0.0,
        charge_tol=charge_tolerance,
        filling_tol=filling_tolerance,
        mu_xtol=1e-4,
        max_mu_iterations=16,
        max_subdivisions=max_refinements,
    )
    charge_result = integrator.solve_mu_and_refine(
        0.5 * float(ndof),
        charge_options,
    )
    charge_s = perf_counter() - charge_t0
    charge_kernel_evals = int(vertex_cache.n_kernel_evals)

    density_t0 = perf_counter()
    density_result = integrator.integrate_density(
        float(charge_result.mu),
        build_density_options(
            density_atol=density_tolerance,
            max_subdivisions=max_refinements,
            consumed_subdivisions=int(charge_result.subdivisions),
        ),
    )
    density_s = perf_counter() - density_t0
    density_kernel_evals = int(vertex_cache.n_kernel_evals) - charge_kernel_evals

    maxrss_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    maxrss_bytes, maxrss_unit = _rss_bytes_from_ru_maxrss(maxrss_raw)
    wall_s = build_s + charge_s + density_s

    return {
        "case": "synthetic_blg_like",
        "repeat": repeat_index,
        "ndof": ndof,
        "n_orbitals": ndof // 4,
        "n_keys": len(hamiltonian),
        "density_key_count": len(keys),
        "n_density_components": len(density_components),
        "n_density_pairs": int(integrator.density_pair_count),
        "refinement_depth": refinement_depth,
        "preview_depth": int(preview_depth),
        "max_refinements": max_refinements,
        "charge_tol": charge_tolerance,
        "filling_tol": filling_tolerance,
        "density_atol": density_tolerance,
        "build_runtime_s": build_s,
        "charge_s": charge_s,
        "density_s": density_s,
        "wall_s": wall_s,
        "peak_rss_raw": maxrss_raw,
        "peak_rss_raw_unit": maxrss_unit,
        "peak_rss_bytes": maxrss_bytes,
        "peak_rss_mb": maxrss_bytes / 1_000_000.0,
        "mu": float(charge_result.mu),
        "charge": float(charge_result.charge),
        "charge_error": float(charge_result.charge_error),
        "density_error_scalar": float(density_result.error_scalar),
        "charge_n_kernel_evals": charge_kernel_evals,
        "density_n_kernel_evals": density_kernel_evals,
        "n_kernel_evals": int(vertex_cache.n_kernel_evals),
        "charge_n_evaluator_evals": int(charge_result.evaluator_evals),
        "density_n_evaluator_evals": int(density_result.evaluator_evals),
        "n_evaluator_evals": int(charge_result.evaluator_evals + density_result.evaluator_evals),
        "n_cached_nodes": int(vertex_cache.size),
        "n_leaves": int(density_result.n_leaves),
        "n_leaf_nodes": int(density_result.n_leaf_nodes),
        "charge_subdivisions": int(charge_result.subdivisions),
        "density_subdivisions": int(density_result.subdivisions),
        "subdivisions": int(charge_result.subdivisions + density_result.subdivisions),
        "leaf_build_count": int(integrator.leaf_build_count),
        "charge_converged": bool(charge_result.converged),
        "density_converged": bool(density_result.converged),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _worker_main() -> None:
    print(json.dumps(_run_perf_case(), sort_keys=True))


def _assert_metric_record(record: dict[str, object]) -> None:
    assert record["case"] == "synthetic_blg_like"
    assert int(record["ndof"]) % 4 == 0
    assert int(record["n_keys"]) >= 3
    assert int(record["n_density_components"]) == 3 * int(record["ndof"])
    assert int(record["n_density_pairs"]) == int(record["ndof"])
    assert int(record["n_cached_nodes"]) == int(record["n_kernel_evals"])
    assert int(record["n_leaves"]) > 0
    assert int(record["n_leaf_nodes"]) > 0
    assert int(record["subdivisions"]) == (
        int(record["charge_subdivisions"]) + int(record["density_subdivisions"])
    )
    assert bool(record["charge_converged"])
    assert bool(record["density_converged"])

    for key in (
        "build_runtime_s",
        "charge_s",
        "density_s",
        "wall_s",
        "peak_rss_bytes",
        "peak_rss_mb",
        "charge_error",
        "density_error_scalar",
    ):
        value = float(record[key])
        assert math.isfinite(value)
        assert value >= 0.0


@requires_native
@pytest.mark.perf
def test_synthetic_blg_runtime_memory_smoke():
    repeats = _env_int("ADAPTIVESIMPLEX_PERF_REPEATS", 1, minimum=1)
    output = os.environ.get("ADAPTIVESIMPLEX_PERF_OUTPUT")
    output_path = Path(output).expanduser() if output else None

    records = []
    for repeat_index in range(repeats):
        env = os.environ.copy()
        env["ADAPTIVESIMPLEX_PERF_REPEAT_INDEX"] = str(repeat_index)
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        record = json.loads(completed.stdout.strip().splitlines()[-1])
        _assert_metric_record(record)
        records.append(record)
        print(json.dumps(record, sort_keys=True))

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True))
                stream.write("\n")


if __name__ == "__main__":
    if "--worker" not in sys.argv:
        raise SystemExit("test_synthetic_blg_perf.py is intended to be run by pytest")
    _worker_main()
