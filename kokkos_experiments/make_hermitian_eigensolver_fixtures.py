"""Generate standalone Hermitian eigensolver fixtures.

The output is intentionally independent of the AdaptiveSimplex native backend.
Each batch contains row-major complex128 Hermitian matrices and NumPy reference
eigenpairs from ``numpy.linalg.eigh``.

Raw binary layout:
  - batch_XXX_matrices_c128.bin:     shape (batch_size, matrix_size, matrix_size)
  - batch_XXX_eigenvalues_f64.bin:   shape (batch_size, matrix_size)
  - batch_XXX_eigenvectors_c128.bin: shape (batch_size, matrix_size, matrix_size)

Complex values are NumPy complex128 values, i.e. interleaved float64 real/imag.
Eigenvectors follow the LAPACK/NumPy convention: column j is the eigenvector for
eigenvalue j.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate batched Hermitian eigensolver test fixtures."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--matrix-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--cases",
        default="random,clustered,degenerate,diagonal",
        help=(
            "Comma-separated case cycle. Supported: random, clustered, "
            "degenerate, diagonal."
        ),
    )
    parser.add_argument(
        "--no-npz",
        action="store_true",
        help="Skip writing .npz convenience files.",
    )
    return parser.parse_args()


def random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    phases = np.where(np.abs(phases) == 0.0, 1.0, phases / np.abs(phases))
    return q * phases.conj()


def spectrum_for_case(
    rng: np.random.Generator,
    case: str,
    n: int,
    sample_index: int,
) -> np.ndarray:
    if case == "random":
        values = rng.uniform(-4.0, 4.0, size=n)
        return np.sort(values)

    if case == "clustered":
        center = rng.uniform(-1.0, 1.0)
        offsets = np.linspace(-1.0, 1.0, n) * 1e-5
        return center + offsets

    if case == "degenerate":
        values = np.linspace(-2.0, 2.0, n)
        if n >= 4:
            values[n // 2] = values[n // 2 - 1]
            values[-1] = values[-2]
        return values

    if case == "diagonal":
        offset = 0.01 * sample_index
        return np.linspace(-3.0, 3.0, n) + offset

    raise ValueError(f"Unsupported fixture case: {case}")


def matrix_for_case(
    rng: np.random.Generator,
    case: str,
    n: int,
    sample_index: int,
) -> np.ndarray:
    values = spectrum_for_case(rng, case, n, sample_index)
    if case == "diagonal":
        return np.diag(values).astype(np.complex128)

    q = random_unitary(rng, n)
    h = q @ np.diag(values) @ q.conj().T
    h = 0.5 * (h + h.conj().T)
    return np.asarray(h, dtype=np.complex128)


def make_batch(
    *,
    rng: np.random.Generator,
    cases: list[str],
    batch_size: int,
    matrix_size: int,
    batch_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    matrices = np.empty((batch_size, matrix_size, matrix_size), dtype=np.complex128)
    labels: list[str] = []
    for item in range(batch_size):
        case = cases[(batch_index * batch_size + item) % len(cases)]
        labels.append(case)
        matrices[item] = matrix_for_case(
            rng,
            case,
            matrix_size,
            batch_index * batch_size + item,
        )

    eigenvalues, eigenvectors = np.linalg.eigh(matrices)
    return matrices, eigenvalues.astype(np.float64), eigenvectors.astype(np.complex128), labels


def write_batch(
    output_dir: Path,
    batch_index: int,
    matrices: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    labels: list[str],
    *,
    write_npz: bool,
) -> dict[str, object]:
    stem = f"batch_{batch_index:03d}"
    matrices_path = output_dir / f"{stem}_matrices_c128.bin"
    eigenvalues_path = output_dir / f"{stem}_eigenvalues_f64.bin"
    eigenvectors_path = output_dir / f"{stem}_eigenvectors_c128.bin"

    np.ascontiguousarray(matrices).tofile(matrices_path)
    np.ascontiguousarray(eigenvalues).tofile(eigenvalues_path)
    np.ascontiguousarray(eigenvectors).tofile(eigenvectors_path)

    npz_path = None
    if write_npz:
        npz_path = output_dir / f"{stem}.npz"
        np.savez(
            npz_path,
            matrices=matrices,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            labels=np.asarray(labels),
        )

    return {
        "batch_index": batch_index,
        "batch_size": int(matrices.shape[0]),
        "matrix_size": int(matrices.shape[1]),
        "case_labels": labels,
        "matrices": matrices_path.name,
        "eigenvalues": eigenvalues_path.name,
        "eigenvectors": eigenvectors_path.name,
        "npz": None if npz_path is None else npz_path.name,
    }


def main() -> None:
    args = parse_args()
    if args.num_batches <= 0:
        raise ValueError("--num-batches must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.matrix_size <= 0:
        raise ValueError("--matrix-size must be positive")

    cases = [case.strip() for case in args.cases.split(",") if case.strip()]
    if not cases:
        raise ValueError("--cases must contain at least one case")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    batches = []
    for batch_index in range(args.num_batches):
        matrices, eigenvalues, eigenvectors, labels = make_batch(
            rng=rng,
            cases=cases,
            batch_size=args.batch_size,
            matrix_size=args.matrix_size,
            batch_index=batch_index,
        )
        batches.append(
            write_batch(
                output_dir,
                batch_index,
                matrices,
                eigenvalues,
                eigenvectors,
                labels,
                write_npz=not args.no_npz,
            )
        )

    manifest = {
        "schema": "adaptivesimplex_hermitian_eigensolver_fixture_v1",
        "dtype_complex": "complex128_interleaved_float64",
        "dtype_real": "float64",
        "layout": "row_major",
        "eigenvector_convention": (
            "eigenvectors[batch,row,col]; column col is the eigenvector for "
            "eigenvalues[batch,col]"
        ),
        "comparison_notes": [
            "Eigenvector signs/phases may differ between solvers.",
            "For degenerate or near-degenerate spectra, compare projectors or residuals.",
            "Always check H*v ~= lambda*v and V^H*V ~= I.",
        ],
        "seed": args.seed,
        "num_batches": args.num_batches,
        "batch_size": args.batch_size,
        "matrix_size": args.matrix_size,
        "cases": cases,
        "batches": batches,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)


if __name__ == "__main__":
    main()
