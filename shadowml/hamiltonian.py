"""Exact diagonalization of the 1D antiferromagnetic Heisenberg chain with random couplings.

H(J) = sum_i J_i (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1}),   open boundary, J_i in [0, 2].

Qubit 0 is the most significant bit, so a state vector reshaped to (2,)*n has
qubit k on axis k.
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


@lru_cache(maxsize=None)
def site_op(p: str, i: int, n: int) -> sp.csr_matrix:
    """Pauli `p` acting on qubit i of n qubits, as a sparse 2^n x 2^n matrix."""
    left = sp.identity(2**i, format="csr")
    right = sp.identity(2 ** (n - i - 1), format="csr")
    return sp.kron(sp.kron(left, sp.csr_matrix(PAULI[p])), right, format="csr")


@lru_cache(maxsize=None)
def bond_op(i: int, j: int, n: int) -> sp.csr_matrix:
    """X_i X_j + Y_i Y_j + Z_i Z_j."""
    return sum(site_op(p, i, n) @ site_op(p, j, n) for p in "XYZ").tocsr()


def hamiltonian(J: np.ndarray) -> sp.csr_matrix:
    n = len(J) + 1
    return sum(J[i] * bond_op(i, i + 1, n) for i in range(n - 1)).tocsr()


def ground_state(J: np.ndarray) -> tuple[float, np.ndarray]:
    H = hamiltonian(np.asarray(J, dtype=float))
    vals, vecs = eigsh(H, k=1, which="SA", tol=1e-10)
    psi = vecs[:, 0]
    return float(vals[0]), psi / np.linalg.norm(psi)


def exact_correlations(psi: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """C_ij = <X_iX_j + Y_iY_j + Z_iZ_j> / 3 for every pair."""
    n = int(np.log2(psi.size))
    return np.array([np.real(np.vdot(psi, bond_op(i, j, n) @ psi)) / 3 for i, j in pairs])


def random_couplings(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    return rng.uniform(0.0, 2.0, size=(size, n - 1))
