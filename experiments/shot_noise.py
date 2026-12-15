"""Check shadow shot noise and readout calibration on bond (0, 1)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shadowml.hamiltonian import exact_correlations, ground_state, random_couplings
from shadowml.shadows import calibrate_readout, estimate_correlations, measure

PAIR = [(0, 1)]
REPEATS = 150
N = 8


def main():
    J = random_couplings(np.random.default_rng(0), N, 1)[0]
    _, psi = ground_state(J)
    C = exact_correlations(psi, PAIR)[0]
    rng = np.random.default_rng(1)
    shots = np.array([100, 300, 1000, 3000])
    theory = np.sqrt((3 - C**2) / shots)
    print(f"C = {C:.6f}, predicted SD * sqrt(T) = {np.sqrt(3 - C**2):.4f}")
    observed = []
    for T, predicted in zip(shots, theory):
        estimates = [estimate_correlations(*measure(psi, T, rng), PAIR)[0]
                     for _ in range(REPEATS)]
        sd = np.std(estimates, ddof=1)
        observed.append(sd)
        print(f"T={T:4d}  SD={sd:.5f}  theory={predicted:.5f}  SD * sqrt(T)={sd*np.sqrt(T):.3f}")

    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    ax.loglog(shots, theory, color="#175384", label=r"Theory $\sqrt{(3-C^2)/T}$")
    ax.loglog(shots, observed, "o", color="#c45120", label=f"Simulation ({REPEATS} repeats)")
    ax.set(title=f"Shadow estimates on bond (0, 1)  •  C = {C:.3f}",
           xlabel="Shots per estimate (T)", ylabel="Standard deviation")
    ax.set_xticks(shots, labels=shots)
    ax.minorticks_off()
    ax.set_yticks([0.02, 0.04, 0.08, 0.16], labels=["0.02", "0.04", "0.08", "0.16"])
    ax.grid(alpha=0.22)
    ax.legend()
    fig.savefig(ROOT / "figures" / "shot_noise.png", dpi=180)
    plt.close(fig)

    # Hold one independent calibration fixed and compare the same noisy shots.
    q = 0.05
    f = calibrate_readout(N, 100_000, rng, q)
    raw, corrected = np.empty((2, REPEATS))
    for i in range(REPEATS):
        bases, signs = measure(psi, 1000, rng, readout_flip=q)
        raw[i] = estimate_correlations(bases, signs, PAIR)[0]
        corrected[i] = estimate_correlations(bases, signs, PAIR, shrink=f)[0]
    print(f"q={q}, T=1000, calibrated shrink={f:.6f}")
    print(f"Mean/C: raw={raw.mean()/C:.4f}, corrected={corrected.mean()/C:.4f}")
    print(f"SD ratio={corrected.std()/raw.std():.4f}, predicted={1/(1-2*q)**2:.4f}")


if __name__ == "__main__":
    main()
