import numpy as np

from shadowml.hamiltonian import exact_correlations, ground_state
from shadowml.shadows import calibrate_readout, estimate_correlations, estimate_pauli, measure


def test_two_qubit_singlet():
    e, psi = ground_state(np.array([1.0]))
    assert np.isclose(e, -3.0)
    assert np.isclose(exact_correlations(psi, [(0, 1)])[0], -1.0)


def test_shadow_estimate_is_unbiased():
    rng = np.random.default_rng(0)
    _, psi = ground_state(np.array([1.0, 0.5, 1.5]))
    exact = exact_correlations(psi, [(0, 1), (1, 2), (2, 3)])
    bases, signs = measure(psi, 40_000, rng)
    est = estimate_correlations(bases, signs, [(0, 1), (1, 2), (2, 3)])
    assert np.allclose(est, exact, atol=0.05)


def test_z_basis_statistics_on_basis_state():
    rng = np.random.default_rng(1)
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0  # |000>
    bases, signs = measure(psi, 30_000, rng)
    assert np.isclose(estimate_pauli(bases, signs, [0], [2]), 1.0, atol=0.05)
    assert np.isclose(estimate_pauli(bases, signs, [1], [0]), 0.0, atol=0.05)


def test_readout_calibration_removes_bias():
    rng = np.random.default_rng(2)
    _, psi = ground_state(np.array([1.0, 1.0]))
    exact = exact_correlations(psi, [(0, 1)])[0]
    q = 0.1
    bases, signs = measure(psi, 60_000, rng, readout_flip=q)
    raw = estimate_correlations(bases, signs, [(0, 1)])[0]
    f = calibrate_readout(3, 50_000, rng, q)
    fixed = estimate_correlations(bases, signs, [(0, 1)], shrink=f)[0]
    assert np.isclose(raw, exact * (1 - 2 * q) ** 2, atol=0.05)
    assert np.isclose(fixed, exact, atol=0.06)


def test_match_fraction_and_factor_nine():
    rng = np.random.default_rng(0)
    _, psi = ground_state(np.array([1.0]))
    bases, signs = measure(psi, 90_000, rng)
    both_z = np.mean(np.all(bases == 2, axis=1))
    assert abs(both_z - 1 / 9) < 0.005
    zz = estimate_pauli(bases, signs, [0, 1], [2, 2])
    assert abs(zz + 1.0) < 0.05


def test_shadow_variance_by_pauli_weight():
    psi = np.zeros(16, dtype=complex)
    psi[0] = 1.0  # |0000> has expectation +1 for every Z string.
    bases, signs = measure(psi, 200_000, np.random.default_rng(0))

    for k in range(1, 5):
        matched = np.all(bases[:, :k] == 2, axis=1)
        v = 3**k * matched * np.prod(signs[:, :k], axis=1)
        assert np.isclose(v.var(), 3**k - 1, rtol=0.1, atol=0), k
        assert np.isclose(v.mean(), estimate_pauli(bases, signs, list(range(k)), [2] * k))
