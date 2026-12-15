"""Randomized single-qubit Pauli measurements (classical shadows, Huang-Kueng-Preskill 2020).

Each shot picks an independent random basis (X, Y or Z) for every qubit, rotates the
state, and samples one bitstring. The shadow estimator of a Pauli string P with support
S is  prod_{k in S} 3 * [basis_k == P_k] * s_k,  where s_k = +-1 is the measured
eigenvalue. Averaging over shots gives an unbiased estimate of <P>.

Readout noise: each measured bit is flipped with probability q. This multiplies every
single-qubit factor by (1 - 2q) in expectation. "Robust shadows" (Chen et al. 2021)
estimate that factor from calibration shots on |0...0> and divide it out.
"""
import numpy as np

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SDG = np.diag([1, -1j])
# Unitary that maps the eigenbasis of the chosen Pauli onto the computational basis.
BASIS_ROT = np.stack([_H, _H @ _SDG, np.eye(2, dtype=complex)])  # 0:X 1:Y 2:Z


def measure(psi: np.ndarray, shots: int, rng: np.random.Generator, readout_flip: float = 0.0):
    """Return (bases, signs), both int arrays of shape (shots, n). signs are +-1."""
    n = int(np.log2(psi.size))
    bases = rng.integers(0, 3, size=(shots, n))
    state = np.broadcast_to(psi.reshape((1,) + (2,) * n), (shots,) + (2,) * n).copy()
    for k in range(n):
        U = BASIS_ROT[bases[:, k]]  # (shots, 2, 2)
        x = np.moveaxis(state, k + 1, -1)
        x = np.einsum("tab,t...b->t...a", U, x)
        state = np.moveaxis(x, -1, k + 1)
    probs = np.abs(state.reshape(shots, -1)) ** 2
    probs /= probs.sum(axis=1, keepdims=True)
    u = rng.random((shots, 1))
    idx = (probs.cumsum(axis=1) < u).sum(axis=1)
    idx = np.minimum(idx, 2**n - 1)
    bits = (idx[:, None] >> np.arange(n - 1, -1, -1)) & 1
    if readout_flip > 0:
        bits ^= (rng.random(bits.shape) < readout_flip).astype(bits.dtype)
    return bases, 1 - 2 * bits


def calibrate_readout(n: int, shots: int, rng: np.random.Generator, readout_flip: float) -> float:
    """Estimate the per-qubit shrink factor f = 1 - 2q from Z-basis shots on |0...0>."""
    bits = (rng.random((shots, n)) < readout_flip).astype(int)
    return float(np.mean(1 - 2 * bits))


def estimate_pauli(bases, signs, support: list[int], paulis: list[int], shrink: float = 1.0) -> float:
    """Shadow estimate of the Pauli string with the given support (paulis coded 0:X 1:Y 2:Z)."""
    match = np.ones(len(bases))
    for k, p in zip(support, paulis):
        match *= 3.0 * (bases[:, k] == p) * signs[:, k] / shrink
    return float(match.mean())


def estimate_correlations(bases, signs, pairs, shrink: float = 1.0) -> np.ndarray:
    """Shadow estimates of C_ij = <XX + YY + ZZ>/3."""
    return np.array([
        np.mean([estimate_pauli(bases, signs, [i, j], [p, p], shrink) for p in range(3)])
        for i, j in pairs
    ])
