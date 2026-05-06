from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DenseReference:
    mu: float
    charge: float
    rho: dict[tuple[int, ...], np.ndarray]
    nk: int


def dimerized_chain(delta: float = 0.2):
    onsite = np.array([[delta, 0.0], [0.0, -delta]], dtype=complex)
    hopping = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    return {
        (0,): onsite + hopping + hopping.T.conj(),
        (1,): hopping,
        (-1,): hopping.T.conj(),
    }


def qiwuzhang(m: float = 1.3):
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return {
        (0, 0): m * sz,
        (1, 0): 0.5 * sz - 0.5j * sx,
        (-1, 0): 0.5 * sz + 0.5j * sx,
        (0, 1): 0.5 * sz - 0.5j * sy,
        (0, -1): 0.5 * sz + 0.5j * sy,
    }


def shifted_spinful_chain(phi: float = np.pi / 3.0):
    hopping = -np.exp(1j * phi) * np.eye(2)
    return {(0,): np.zeros((2, 2)), (1,): hopping, (-1,): hopping.conj().T}


def fermi_dirac(energies: np.ndarray, mu: float) -> np.ndarray:
    occupation = np.where(energies < mu, 1.0, 0.0)
    occupation = np.where(energies == mu, 0.5, occupation)
    return occupation.astype(float, copy=False)


def tb_to_kfunc(tb):
    keys = np.asarray(list(tb.keys()), dtype=float)
    matrices = np.asarray(list(tb.values()), dtype=complex)

    def kfunc(k: np.ndarray) -> np.ndarray:
        k = np.asarray(k, dtype=float)
        single_point = k.ndim == 1
        if single_point:
            k = k[np.newaxis, :]

        phase = np.exp(-1j * np.dot(k, keys.T))
        hamiltonian = np.tensordot(phase, matrices, axes=(1, 0))

        if single_point:
            return hamiltonian[0]
        return hamiltonian

    return kfunc


def max_density_error(
    lhs: dict[tuple[int, ...], np.ndarray],
    rhs: dict[tuple[int, ...], np.ndarray],
) -> float:
    return max(float(np.max(np.abs(lhs[key] - rhs[key]))) for key in rhs)


def max_density_estimate(error: dict[tuple[int, ...], np.ndarray] | None) -> float:
    if error is None:
        return float("nan")
    return max(float(np.max(np.abs(matrix))) for matrix in error.values())


def assert_estimator_covers_actual(
    actual_error: float,
    reported_error: float,
    *,
    factor: float = 2.0,
    slack: float = 1e-12,
) -> None:
    assert actual_error <= factor * reported_error + slack


def dense_grid_data(tb, nk: int):
    ndim = len(next(iter(tb)))
    hkfunc = tb_to_kfunc(tb)
    axes = [np.linspace(-np.pi, np.pi, nk, endpoint=False) for _ in range(ndim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    points = np.stack([axis.ravel() for axis in mesh], axis=-1)
    h_k = hkfunc(points)
    if h_k.ndim == 2:
        h_k = h_k[np.newaxis, ...]
    eigenvalues, eigenvectors = np.linalg.eigh(h_k)
    return points, eigenvalues, eigenvectors


def dense_charge_from_data(data, mu: float) -> float:
    _points, eigenvalues, _eigenvectors = data
    occupation = fermi_dirac(eigenvalues, mu)
    return float(np.mean(np.sum(occupation, axis=-1)))


def dense_mu_from_data(data, *, filling: float, mu_guess: float = 0.0) -> tuple[float, float]:
    del mu_guess
    _points, eigenvalues, _eigenvectors = data
    flattened = np.sort(np.asarray(eigenvalues, dtype=float).reshape(-1))
    total_levels = flattened.size
    target_total = float(filling) * eigenvalues.shape[0]
    if target_total <= 0:
        mu = float(flattened[0] - 1.0)
        return mu, dense_charge_from_data(data, mu)
    if target_total >= total_levels:
        mu = float(flattened[-1] + 1.0)
        return mu, dense_charge_from_data(data, mu)

    lower_index = int(np.floor(target_total)) - 1
    upper_index = int(np.ceil(target_total))
    if abs(target_total - round(target_total)) < 1e-12:
        lower = flattened[max(int(round(target_total)) - 1, 0)]
        upper = flattened[min(int(round(target_total)), total_levels - 1)]
        mu = float(0.5 * (lower + upper))
    else:
        lower = flattened[max(lower_index, 0)]
        upper = flattened[min(upper_index, total_levels - 1)]
        mu = float(0.5 * (lower + upper))
    return mu, dense_charge_from_data(data, mu)


def dense_density_from_data(data, mu: float, keys: list[tuple[int, ...]]):
    points, eigenvalues, eigenvectors = data
    occupation = fermi_dirac(eigenvalues, mu)
    density_matrix_k = (
        eigenvectors
        * occupation[:, np.newaxis, :]
        @ eigenvectors.conj().transpose(0, 2, 1)
    )

    rho = {}
    for key in keys:
        phase = np.exp(1j * np.dot(points, np.asarray(key, dtype=float)))
        rho[key] = np.einsum("k,kab->ab", phase / points.shape[0], density_matrix_k)
    return rho


def converged_dense_reference(
    tb,
    *,
    keys: list[tuple[int, ...]],
    target_tol: float,
    nk_start: int,
    nk_max: int,
    mu: float | None = None,
    filling: float | None = None,
) -> DenseReference:
    if (mu is None) == (filling is None):
        raise ValueError("Exactly one of mu or filling must be provided")

    previous = None
    nk = nk_start
    while True:
        data = dense_grid_data(tb, nk)
        if mu is None:
            resolved_mu, charge = dense_mu_from_data(data, filling=filling)
        else:
            resolved_mu = float(mu)
            charge = dense_charge_from_data(data, resolved_mu)

        reference = DenseReference(
            mu=resolved_mu,
            charge=charge,
            rho=dense_density_from_data(data, resolved_mu, keys),
            nk=nk,
        )
        if previous is not None:
            if (
                abs(reference.mu - previous.mu) <= target_tol
                and abs(reference.charge - previous.charge) <= target_tol
                and max_density_error(reference.rho, previous.rho) <= target_tol
            ):
                return reference

        if nk >= nk_max:
            raise AssertionError(f"Dense reference did not self-converge by nk={nk_max}")
        previous = reference
        nk = 2 * nk - 1
