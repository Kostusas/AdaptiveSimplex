"""Benchmark AdaptiveSimplex directly on exported MeanFi/sc-blg BLG workloads.

The workloads are produced by MeanFi's
``research/sc_blg/export_adaptivesimplex_blg_workloads.py`` script.  This script
does not run an SCF loop; it times the native zero-temperature integration stages
that a single fixed-filling density-map evaluation uses.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import statistics
import sys
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from adaptivesimplex.backend import (
    _GEOM_TOL,
    AdaptiveIntegrator,
    build_charge_options,
    build_density_options,
    build_extension_runtime,
)
from adaptivesimplex.solve import (
    _prepare_density_components,
    density_matrix_at_mu_zero_temp,
    density_matrix_zero_temp,
    full_density_components,
)


DEFAULT_WORKLOAD_DIR = Path("/private/tmp/sc-blg-adaptivesimplex-workloads")
DEFAULT_OUTPUT_DIR = Path("/private/tmp/sc-blg-adaptivesimplex-benchmark")


def comma_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def comma_ints(value: str) -> list[int]:
    return [int(part) for part in comma_strings(value)]


def comma_floats(value: str) -> list[float]:
    return [float(part) for part in comma_strings(value)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run direct AdaptiveSimplex benchmarks on exported BLG workloads."
    )
    parser.add_argument("--workload", type=Path, action="append", default=[])
    parser.add_argument("--workload-dir", type=Path, default=DEFAULT_WORKLOAD_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--key-sets", default="onsite,historical_active,scf")
    parser.add_argument("--refinement-depths", default="0,1,2,3")
    parser.add_argument("--density-tols", default="1e-2")
    parser.add_argument("--charge-tols", default="1e-2")
    parser.add_argument("--filling-tols", default="1e-2")
    parser.add_argument("--max-refinements", default="500")
    parser.add_argument(
        "--workspace-precisions",
        default="64",
        help=(
            "Recorded as benchmark metadata. The current native backend uses double "
            "precision internally, so values other than 64 do not change the code path."
        ),
    )
    parser.add_argument("--max-mu-iterations", type=int, default=None)
    parser.add_argument("--mu-xtol", type=float, default=None)
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    raise TypeError(f"Cannot JSON encode {type(value).__name__}")


def load_workloads(args: argparse.Namespace) -> list[Path]:
    paths = [path.expanduser().resolve() for path in args.workload]
    if not paths:
        paths = sorted(args.workload_dir.expanduser().resolve().glob("*.pkl"))
    if args.smoke_test:
        paths = paths[:1]
    if not paths:
        raise FileNotFoundError(
            f"No workload pickle files found. Run the MeanFi exporter first or pass --workload. "
            f"Looked in {args.workload_dir}."
        )
    return paths


def load_workload(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if payload.get("schema") != "meanfi_adaptivesimplex_blg_workload_v1":
        raise ValueError(f"Unsupported workload schema in {path}")
    return payload


def normalize_tb(tb: dict) -> dict[tuple[int, ...], np.ndarray]:
    return {tuple(key): np.asarray(value, dtype=complex) for key, value in dict(tb).items()}


def normalize_keys(keys: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    return [tuple(int(part) for part in key) for key in keys]


def infer_ndof(hamiltonian: dict[tuple[int, ...], np.ndarray]) -> int:
    return int(next(iter(hamiltonian.values())).shape[0])


def normalize_components(
    entries: list[Any],
) -> list[tuple[int, int, tuple[int, ...]]]:
    components: list[tuple[int, int, tuple[int, ...]]] = []
    for entry in entries:
        if len(entry) != 3:
            raise ValueError("density component entries must have length 3")
        row, col, key = entry
        components.append((int(row), int(col), tuple(int(part) for part in key)))
    return components


def normalize_legacy_coordinate_entries(
    entries: list[Any],
) -> list[tuple[int, int, tuple[int, ...]]]:
    components: list[tuple[int, int, tuple[int, ...]]] = []
    for entry in entries:
        if len(entry) != 3:
            raise ValueError("legacy coordinate entries must have length 3")
        key, row, col = entry
        components.append((int(row), int(col), tuple(int(part) for part in key)))
    return components


def density_components_for_case(
    workload: dict[str, Any],
    key_set: str,
    keys: list[tuple[int, ...]],
    ndof: int,
) -> list[tuple[int, int, tuple[int, ...]]]:
    component_sets = workload.get("density_components", {})
    payload = component_sets.get(key_set)
    if payload is not None:
        return normalize_components(payload["entries"])

    coordinate_sets = workload.get("coordinate_sets", {})
    payload = coordinate_sets.get(key_set)
    if payload is None:
        return full_density_components(keys, size=ndof)
    return normalize_legacy_coordinate_entries(payload["entries"])


def base_case_row(
    *,
    workload_path: Path,
    workload: dict[str, Any],
    key_set: str,
    keys: list[tuple[int, ...]],
    density_components: list[tuple[int, int, tuple[int, ...]]],
    refinement_depth: int,
    density_tol: float,
    charge_tol: float,
    filling_tol: float,
    max_refinements: int,
    workspace_precision: int,
    repeat_index: int,
) -> dict[str, Any]:
    metadata = workload["metadata"]
    ndof = int(metadata.get("ndof", infer_ndof(normalize_tb(workload["hamiltonian"]))))
    ndim = int(metadata.get("ndim", len(next(iter(workload["hamiltonian"])))))
    preview_depth = refinement_depth + 1
    return {
        "workload": workload_path.name,
        "label": workload["label"],
        "actual_U_meV": metadata["actual_U_meV"],
        "actual_nu": metadata["actual_nu"],
        "u_idx": metadata["u_idx"],
        "f_idx": metadata["f_idx"],
        "mode": "",
        "status": "ok",
        "error": "",
        "repeat": repeat_index,
        "key_set": key_set,
        "n_keys": len(keys),
        "n_density_components": len(density_components),
        "n_density_pairs": len({(row, col) for row, col, _key in density_components}),
        "ndim": ndim,
        "ndof": ndof,
        "refinement_depth": refinement_depth,
        "preview_depth": preview_depth,
        "preview_leaf_factor": 2**preview_depth,
        "density_tol": density_tol,
        "charge_tol": charge_tol,
        "filling_tol": filling_tol,
        "max_refinements": max_refinements,
        "workspace_precision_requested": workspace_precision,
        "workspace_precision_backend": 64,
    }


def make_integrator(
    hamiltonian: dict[tuple[int, ...], np.ndarray],
    keys: list[tuple[int, ...]],
    density_components: list[tuple[int, int, tuple[int, ...]]],
    refinement_depth: int,
    *,
    trace: bool,
) -> tuple[Any, Any, Any, int, float]:
    t0 = perf_counter()
    geometry, vertex_cache, preview_depth = build_extension_runtime(
        hamiltonian,
        refinement_depth=refinement_depth,
    )
    prepared_components = _prepare_density_components(
        hamiltonian,
        keys,
        density_components,
    )
    integrator = AdaptiveIntegrator(
        geometry,
        vertex_cache,
        np.ascontiguousarray(np.asarray(prepared_components.keys, dtype=np.float64)),
        np.ascontiguousarray(prepared_components.rows),
        np.ascontiguousarray(prepared_components.cols),
        np.ascontiguousarray(prepared_components.key_indices),
        preview_depth,
        float(_GEOM_TOL),
    )
    if trace and hasattr(integrator, "set_trace_enabled"):
        integrator.set_trace_enabled(True)
    return geometry, vertex_cache, integrator, preview_depth, perf_counter() - t0


def fixed_filling_staged(
    *,
    hamiltonian: dict[tuple[int, ...], np.ndarray],
    keys: list[tuple[int, ...]],
    density_components: list[tuple[int, int, tuple[int, ...]]],
    target_filling: float,
    mu_guess: float,
    mu_xtol: float,
    max_mu_iterations: int | None,
    refinement_depth: int,
    density_tol: float,
    charge_tol: float,
    filling_tol: float,
    max_refinements: int,
    trace: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _geometry, vertex_cache, integrator, _preview_depth, build_s = make_integrator(
        hamiltonian,
        keys,
        density_components,
        refinement_depth,
        trace=trace,
    )
    charge_options = build_charge_options(
        mu_guess=mu_guess,
        charge_tol=charge_tol,
        filling_tol=filling_tol,
        mu_xtol=mu_xtol,
        max_mu_iterations=max_mu_iterations,
        max_subdivisions=max_refinements,
    )
    charge_t0 = perf_counter()
    charge_result = integrator.solve_mu_and_refine(float(target_filling), charge_options)
    charge_s = perf_counter() - charge_t0
    charge_kernel_evals = int(vertex_cache.n_kernel_evals)

    density_options = build_density_options(
        density_atol=density_tol,
        max_subdivisions=max_refinements,
        consumed_subdivisions=int(charge_result.subdivisions),
    )
    density_t0 = perf_counter()
    density_result = integrator.integrate_density(float(charge_result.mu), density_options)
    density_s = perf_counter() - density_t0
    density_kernel_evals = int(vertex_cache.n_kernel_evals) - charge_kernel_evals

    ndof = infer_ndof(hamiltonian)
    trace_events = []
    if trace and hasattr(integrator, "trace_events"):
        trace_events = [dict(event) for event in integrator.trace_events()]

    record = {
        "build_runtime_s": build_s,
        "charge_s": charge_s,
        "density_s": density_s,
        "wall_s": build_s + charge_s + density_s,
        "mu": float(charge_result.mu),
        "charge": float(charge_result.charge),
        "charge_error": float(charge_result.charge_error),
        "dcharge_dmu": float(charge_result.dcharge_dmu),
        "charge_root_iterations": int(charge_result.root_iterations),
        "charge_integration_calls": int(charge_result.charge_integration_calls),
        "charge_n_kernel_evals": charge_kernel_evals,
        "density_n_kernel_evals": density_kernel_evals,
        "n_kernel_evals": int(vertex_cache.n_kernel_evals),
        "unique_evals": int(vertex_cache.n_kernel_evals),
        "charge_n_evaluator_evals": int(charge_result.evaluator_evals),
        "density_n_evaluator_evals": int(density_result.evaluator_evals),
        "n_evaluator_evals": int(charge_result.evaluator_evals + density_result.evaluator_evals),
        "charge_leaf_visits_est": float(charge_result.evaluator_evals) / float(ndof),
        "n_cached_nodes": int(vertex_cache.size),
        "n_leaves": int(density_result.n_leaves),
        "n_leaf_nodes": int(density_result.n_leaf_nodes),
        "charge_subdivisions": int(charge_result.subdivisions),
        "density_subdivisions": int(density_result.subdivisions),
        "subdivisions": int(charge_result.subdivisions + density_result.subdivisions),
        "density_component_count": int(integrator.density_component_count),
        "density_pair_count": int(integrator.density_pair_count),
        "leaf_build_count": int(integrator.leaf_build_count),
        "charge_converged": bool(charge_result.converged),
        "density_converged": bool(density_result.converged),
    }
    return record, trace_events


def fixed_mu_density(
    *,
    hamiltonian: dict[tuple[int, ...], np.ndarray],
    keys: list[tuple[int, ...]],
    density_components: list[tuple[int, int, tuple[int, ...]]],
    mu: float,
    refinement_depth: int,
    density_tol: float,
    max_refinements: int,
) -> dict[str, Any]:
    t0 = perf_counter()
    _rho, _error, info = density_matrix_at_mu_zero_temp(
        hamiltonian,
        mu=float(mu),
        keys=keys,
        density_components=density_components,
        density_atol=density_tol,
        max_subdivisions=max_refinements,
        refinement_depth=refinement_depth,
    )
    wall_s = perf_counter() - t0
    return {
        "wall_s": wall_s,
        "mu": float(mu),
        "n_kernel_evals": int(info.n_kernel_evals),
        "unique_evals": int(info.unique_evals),
        "n_evaluator_evals": int(info.n_evaluator_evals),
        "n_cached_nodes": int(info.n_cached_nodes),
        "n_leaves": int(info.n_leaves),
        "n_leaf_nodes": int(info.n_leaf_nodes),
        "subdivisions": int(info.subdivisions),
        "density_converged": True,
    }


def full_high_level(
    *,
    hamiltonian: dict[tuple[int, ...], np.ndarray],
    keys: list[tuple[int, ...]],
    density_components: list[tuple[int, int, tuple[int, ...]]],
    target_filling: float,
    mu_guess: float,
    mu_xtol: float,
    max_mu_iterations: int | None,
    refinement_depth: int,
    density_tol: float,
    charge_tol: float,
    filling_tol: float,
    max_refinements: int,
) -> dict[str, Any]:
    t0 = perf_counter()
    _rho, _error, mu, info = density_matrix_zero_temp(
        hamiltonian,
        filling=float(target_filling),
        keys=keys,
        density_components=density_components,
        charge_tol=charge_tol,
        filling_tol=filling_tol,
        density_atol=density_tol,
        mu_guess=mu_guess,
        mu_xtol=mu_xtol,
        max_mu_iterations=max_mu_iterations,
        max_subdivisions=max_refinements,
        refinement_depth=refinement_depth,
    )
    wall_s = perf_counter() - t0
    return {
        "wall_s": wall_s,
        "mu": float(mu),
        "charge": float(info.charge),
        "charge_error": float(info.charge_error),
        "dcharge_dmu": float(info.dcharge_dmu),
        "charge_root_iterations": int(info.root_iterations),
        "charge_integration_calls": int(info.charge_integration_calls),
        "charge_n_kernel_evals": int(info.charge_n_kernel_evals),
        "density_n_kernel_evals": int(info.density_n_kernel_evals),
        "n_kernel_evals": int(info.n_kernel_evals),
        "unique_evals": int(info.unique_evals),
        "charge_n_evaluator_evals": int(info.charge_n_evaluator_evals),
        "density_n_evaluator_evals": int(info.density_n_evaluator_evals),
        "n_evaluator_evals": int(info.n_evaluator_evals),
        "n_cached_nodes": int(info.n_cached_nodes),
        "n_leaves": int(info.n_leaves),
        "n_leaf_nodes": int(info.n_leaf_nodes),
        "subdivisions": int(info.subdivisions),
        "charge_integral_atol": float(info.charge_integral_atol),
        "filling_atol": float(info.filling_atol),
        "charge_converged": True,
        "density_converged": True,
    }


def failed_row(base: dict[str, Any], mode: str, exc: BaseException) -> dict[str, Any]:
    row = dict(base)
    row.update(
        {
            "mode": mode,
            "status": "failed",
            "error": "".join(traceback.format_exception_only(type(exc), exc)).strip(),
        }
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]]) -> None:
    staged = [
        row
        for row in rows
        if row.get("mode") == "staged_fixed_filling" and row.get("status") == "ok"
    ]
    if not staged:
        print("No successful staged runs.")
        return
    print("\nStaged fixed-filling summary:")
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in staged:
        key = (
            row["label"],
            row["key_set"],
            row["refinement_depth"],
            row["density_tol"],
            row["charge_tol"],
            row["filling_tol"],
        )
        groups.setdefault(key, []).append(row)
    for key, group in sorted(groups.items()):
        wall = statistics.mean(float(row["wall_s"]) for row in group)
        charge = statistics.mean(float(row["charge_s"]) for row in group)
        density = statistics.mean(float(row["density_s"]) for row in group)
        evals = statistics.mean(float(row["n_evaluator_evals"]) for row in group)
        unique = statistics.mean(float(row["unique_evals"]) for row in group)
        print(
            f"{key[0]:>11} {key[1]:>17} depth={key[2]} "
            f"charge_tol={key[4]:g} filling_tol={key[5]:g} "
            f"wall={wall:8.3f}s charge={charge:8.3f}s density={density:8.3f}s "
            f"evals={evals:10.0f} unique={unique:7.0f}"
        )


def write_plots(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot generation.", file=sys.stderr)
        return

    staged = [
        row
        for row in rows
        if row.get("mode") == "staged_fixed_filling" and row.get("status") == "ok"
    ]
    if not staged:
        return

    def groups():
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in staged:
            grouped.setdefault((row["label"], row["key_set"]), []).append(row)
        for key, group in sorted(grouped.items()):
            yield key, sorted(group, key=lambda item: int(item["refinement_depth"]))

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for (label, key_set), group in groups():
        ax.plot(
            [int(row["refinement_depth"]) for row in group],
            [float(row["wall_s"]) for row in group],
            marker="o",
            label=f"{label} / {key_set}",
        )
    ax.set_xlabel("refinement_depth")
    ax.set_ylabel("staged fixed-filling walltime [s]")
    ax.set_yscale("log")
    ax.legend(fontsize=8, ncols=2)
    fig.savefig(output_dir / "walltime_by_refinement_depth.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for (label, key_set), group in groups():
        ax.plot(
            [int(row["refinement_depth"]) for row in group],
            [float(row["n_evaluator_evals"]) for row in group],
            marker="o",
            label=f"{label} / {key_set}",
        )
    ax.set_xlabel("refinement_depth")
    ax.set_ylabel("evaluator evals")
    ax.set_yscale("log")
    ax.legend(fontsize=8, ncols=2)
    fig.savefig(output_dir / "evaluator_evals_by_refinement_depth.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    scf_rows = [row for row in staged if row["key_set"] == "scf"]
    x_positions = np.arange(len(scf_rows))
    labels = [f"{row['label']}\nd={row['refinement_depth']}" for row in scf_rows]
    charge = np.asarray([float(row["charge_s"]) for row in scf_rows])
    density = np.asarray([float(row["density_s"]) for row in scf_rows])
    build = np.asarray([float(row["build_runtime_s"]) for row in scf_rows])
    ax.bar(x_positions, build, label="build")
    ax.bar(x_positions, charge, bottom=build, label="charge solve")
    ax.bar(x_positions, density, bottom=build + charge, label="density")
    ax.set_xticks(x_positions, labels, rotation=45, ha="right")
    ax.set_ylabel("walltime [s]")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.savefig(output_dir / "stage_times_scf_keys.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    workload_paths = load_workloads(args)
    key_sets = comma_strings(args.key_sets)
    refinement_depths = comma_ints(args.refinement_depths)
    density_tols = comma_floats(args.density_tols)
    charge_tols = comma_floats(args.charge_tols)
    filling_tols = comma_floats(args.filling_tols)
    max_refinement_values = comma_ints(args.max_refinements)
    workspace_precisions = comma_ints(args.workspace_precisions)

    if any(precision != 64 for precision in workspace_precisions):
        print(
            "Note: AdaptiveSimplex native backend is currently double precision; "
            "--workspace-precisions is recorded as metadata only.",
            file=sys.stderr,
        )

    rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    for workload_path in workload_paths:
        workload = load_workload(workload_path)
        hamiltonian = normalize_tb(workload["hamiltonian"])
        settings = workload["settings"]
        mu_xtol = args.mu_xtol if args.mu_xtol is not None else float(settings["mu_tol"])
        for key_set in key_sets:
            if key_set not in workload["key_sets"]:
                raise KeyError(f"{workload_path.name} has no key set {key_set!r}")
            keys = normalize_keys(workload["key_sets"][key_set])
            density_components = density_components_for_case(
                workload,
                key_set,
                keys,
                infer_ndof(hamiltonian),
            )
            for refinement_depth in refinement_depths:
                for density_tol in density_tols:
                    for charge_tol in charge_tols:
                        for filling_tol in filling_tols:
                            for max_refinements in max_refinement_values:
                                for workspace_precision in workspace_precisions:
                                    for warmup_index in range(args.warmup):
                                        fixed_filling_staged(
                                            hamiltonian=hamiltonian,
                                            keys=keys,
                                            density_components=density_components,
                                            target_filling=float(workload["target_filling"]),
                                            mu_guess=float(workload["mu_guess"]),
                                            mu_xtol=mu_xtol,
                                            max_mu_iterations=args.max_mu_iterations,
                                            refinement_depth=refinement_depth,
                                            density_tol=density_tol,
                                            charge_tol=charge_tol,
                                            filling_tol=filling_tol,
                                            max_refinements=max_refinements,
                                            trace=False,
                                        )
                                        print(
                                            f"warmup {warmup_index + 1}/{args.warmup}: "
                                            f"{workload['label']} {key_set} depth={refinement_depth}"
                                        )

                                    for repeat_index in range(args.repeat):
                                        base = base_case_row(
                                            workload_path=workload_path,
                                            workload=workload,
                                            key_set=key_set,
                                            keys=keys,
                                            density_components=density_components,
                                            refinement_depth=refinement_depth,
                                            density_tol=density_tol,
                                            charge_tol=charge_tol,
                                            filling_tol=filling_tol,
                                            max_refinements=max_refinements,
                                            workspace_precision=workspace_precision,
                                            repeat_index=repeat_index,
                                        )
                                        try:
                                            staged, trace_events = fixed_filling_staged(
                                                hamiltonian=hamiltonian,
                                                keys=keys,
                                                density_components=density_components,
                                                target_filling=float(workload["target_filling"]),
                                                mu_guess=float(workload["mu_guess"]),
                                                mu_xtol=mu_xtol,
                                                max_mu_iterations=args.max_mu_iterations,
                                                refinement_depth=refinement_depth,
                                                density_tol=density_tol,
                                                charge_tol=charge_tol,
                                                filling_tol=filling_tol,
                                                max_refinements=max_refinements,
                                                trace=args.trace and repeat_index == 0,
                                            )
                                            row = dict(base)
                                            row.update(staged)
                                            row["mode"] = "staged_fixed_filling"
                                            rows.append(row)
                                            for event_index, event in enumerate(trace_events):
                                                trace_row = dict(base)
                                                trace_row.update(event)
                                                trace_row["mode"] = "native_trace"
                                                trace_row["event_index"] = event_index
                                                trace_rows.append(trace_row)
                                            pilot_mu = float(staged["mu"])
                                        except BaseException as exc:
                                            rows.append(failed_row(base, "staged_fixed_filling", exc))
                                            pilot_mu = float("nan")

                                        if np.isfinite(pilot_mu):
                                            try:
                                                fixed_mu = fixed_mu_density(
                                                    hamiltonian=hamiltonian,
                                                    keys=keys,
                                                    density_components=density_components,
                                                    mu=pilot_mu,
                                                    refinement_depth=refinement_depth,
                                                    density_tol=density_tol,
                                                    max_refinements=max_refinements,
                                                )
                                                row = dict(base)
                                                row.update(fixed_mu)
                                                row["mode"] = "fixed_mu_density"
                                                rows.append(row)
                                            except BaseException as exc:
                                                rows.append(failed_row(base, "fixed_mu_density", exc))

                                        try:
                                            full = full_high_level(
                                                hamiltonian=hamiltonian,
                                                keys=keys,
                                                density_components=density_components,
                                                target_filling=float(workload["target_filling"]),
                                                mu_guess=float(workload["mu_guess"]),
                                                mu_xtol=mu_xtol,
                                                max_mu_iterations=args.max_mu_iterations,
                                                refinement_depth=refinement_depth,
                                                density_tol=density_tol,
                                                charge_tol=charge_tol,
                                                filling_tol=filling_tol,
                                                max_refinements=max_refinements,
                                            )
                                            row = dict(base)
                                            row.update(full)
                                            row["mode"] = "full_high_level"
                                            rows.append(row)
                                        except BaseException as exc:
                                            rows.append(failed_row(base, "full_high_level", exc))

    summary_csv = output_dir / "blg_adaptivesimplex_benchmark.csv"
    summary_json = output_dir / "blg_adaptivesimplex_benchmark.json"
    trace_csv = output_dir / "blg_adaptivesimplex_trace.csv"
    write_csv(summary_csv, rows)
    summary_json.write_text(json.dumps(rows, indent=2, default=json_ready))
    write_csv(trace_csv, trace_rows)
    print(f"\nWrote summary CSV: {summary_csv}")
    print(f"Wrote summary JSON: {summary_json}")
    if trace_rows:
        print(f"Wrote native trace CSV: {trace_csv}")
    write_plots(output_dir, rows)
    summarize(rows)


if __name__ == "__main__":
    main()
