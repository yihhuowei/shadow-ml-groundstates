"""Reproduce every figure and number in the README.

    python experiments/run_all.py            # ~2-4 minutes on a laptop CPU
"""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shadowml.hamiltonian import exact_correlations, ground_state, random_couplings
from shadowml.models import GlobalModel, LocalModel
from shadowml.shadows import calibrate_readout, estimate_correlations, measure

N_QUBITS = 8
PAIRS = [(i, i + 1) for i in range(N_QUBITS - 1)]
TRAIN_SIZES = [10, 20, 40, 80, 160]
SHOTS = 500
N_TEST = 100
SEEDS = [0, 1, 2]
READOUT_Q = 0.05
RADIUS = 2
RADII = [1, 2, 3, 6]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_dataset(seed):
    rng = np.random.default_rng(seed)
    n_train = max(TRAIN_SIZES)
    J = random_couplings(rng, N_QUBITS, n_train + N_TEST)
    psis = [ground_state(j)[1] for j in J]
    exact = np.array([exact_correlations(p, PAIRS) for p in psis])
    shadows = {}
    for q in (0.0, READOUT_Q):
        bases_signs = [measure(p, max(1000, SHOTS), rng, readout_flip=q) for p in psis[:n_train]]
        shadows[q] = bases_signs
    f_hat = calibrate_readout(N_QUBITS, 20_000, rng, READOUT_Q)
    return J, exact, shadows, f_hat


def labels(shadow_list, shots, shrink=1.0):
    return np.array([estimate_correlations(b[:shots], s[:shots], PAIRS, shrink) for b, s in shadow_list])


def main():
    t0 = time.time()
    out = {"n_qubits": N_QUBITS, "shots_per_state": SHOTS, "n_test": N_TEST, "seeds": SEEDS}
    curves = {k: [] for k in ["mean", "rbf", "dirichlet", "local"]}
    shot_curve, noise_curves, label_err = [], {"raw": [], "calibrated": []}, []
    radius_curve = []
    shot_grid = [50, 100, 250, 500, 1000]
    example = None
    for seed in SEEDS:
        J, exact, shadows, f_hat = build_dataset(seed)
        n_train = max(TRAIN_SIZES)
        Jtr, Jte, Cte = J[:n_train], J[n_train:], exact[n_train:]
        Ytr = labels(shadows[0.0], SHOTS)
        label_err.append(rmse(Ytr, exact[:n_train]))
        row = {k: [] for k in curves}
        for N in TRAIN_SIZES:
            row["mean"].append(rmse(np.broadcast_to(Ytr[:N].mean(0), Cte.shape), Cte))
            for name, model in [("rbf", GlobalModel("rbf")), ("dirichlet", GlobalModel("dirichlet")), ("local", LocalModel(RADIUS))]:
                row[name].append(rmse(model.fit(Jtr[:N], Ytr[:N]).predict(Jte), Cte))
        for k in curves:
            curves[k].append(row[k])
        shot_curve.append([rmse(LocalModel(RADIUS).fit(Jtr[:80], labels(shadows[0.0][:80], T)).predict(Jte), Cte) for T in shot_grid])
        radius_curve.append([rmse(LocalModel(r).fit(Jtr[:80], Ytr[:80]).predict(Jte), Cte) for r in RADII])
        noisy_raw = labels(shadows[READOUT_Q], SHOTS)
        noisy_cal = labels(shadows[READOUT_Q], SHOTS, shrink=f_hat)
        noise_curves["raw"].append([rmse(LocalModel(RADIUS).fit(Jtr[:N], noisy_raw[:N]).predict(Jte), Cte) for N in TRAIN_SIZES])
        noise_curves["calibrated"].append([rmse(LocalModel(RADIUS).fit(Jtr[:N], noisy_cal[:N]).predict(Jte), Cte) for N in TRAIN_SIZES])
        if seed == SEEDS[0]:
            m = LocalModel(RADIUS).fit(Jtr, Ytr)
            example = (Jte[0], Cte[0], m.predict(Jte[:1])[0])
        print(f"seed {seed} done ({time.time() - t0:.0f}s)")

    def mstd(x):
        x = np.array(x)
        return x.mean(0).tolist(), x.std(0).tolist()

    out["train_sizes"] = TRAIN_SIZES
    out["label_rmse_500_shots"] = float(np.mean(label_err))
    out["test_rmse"] = {k: dict(zip(["mean", "std"], mstd(v))) for k, v in curves.items()}
    out["shots_grid"] = shot_grid
    out["test_rmse_vs_shots_local_N80"] = dict(zip(["mean", "std"], mstd(shot_curve)))
    out["local_radius"] = RADIUS
    out["radii"] = RADII
    out["test_rmse_vs_radius_N80"] = dict(zip(["mean", "std"], mstd(radius_curve)))
    out["readout_q"] = READOUT_Q
    out["test_rmse_readout_noise_local"] = {k: dict(zip(["mean", "std"], mstd(v))) for k, v in noise_curves.items()}
    out["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    labels_ = {"mean": "predict training mean", "rbf": "global RBF kernel", "dirichlet": "global Dirichlet kernel", "local": f"local model (r = {RADIUS})"}
    for k, lab in labels_.items():
        m, s = np.mean(curves[k], 0), np.std(curves[k], 0)
        ax[0].errorbar(TRAIN_SIZES, m, yerr=s, marker="o", capsize=3, label=lab)
    ax[0].set(xscale="log", xlabel="training ground states N", ylabel="test RMSE of $C_{i,i+1}$", title=f"Learning curves ({N_QUBITS} qubits, {SHOTS} shots/state)")
    ax[0].legend(fontsize=8)
    m, s = np.mean(shot_curve, 0), np.std(shot_curve, 0)
    ax[1].errorbar(shot_grid, m, yerr=s, marker="o", capsize=3, color="C3")
    ax[1].set(xscale="log", xlabel="shots per training state T", ylabel="test RMSE", title=f"Local model (r = {RADIUS}), N = 80")
    for k, c in [("raw", "C1"), ("calibrated", "C2")]:
        m, s = np.mean(noise_curves[k], 0), np.std(noise_curves[k], 0)
        ax[2].errorbar(TRAIN_SIZES, m, yerr=s, marker="o", capsize=3, color=c, label=f"{k} shadows")
    m = np.mean(curves["local"], 0)
    ax[2].plot(TRAIN_SIZES, m, "k--", lw=1, label="noiseless readout")
    ax[2].set(xscale="log", xlabel="training ground states N", ylabel="test RMSE", title=f"Readout flips q = {READOUT_Q}")
    ax[2].legend(fontsize=8)
    m, s = np.mean(radius_curve, 0), np.std(radius_curve, 0)
    ax[3].errorbar(RADII, m, yerr=s, marker="o", capsize=3, color="C4")
    ax[3].set(xlabel="locality radius r (bonds)", ylabel="test RMSE", title="Local model, N = 80", xticks=RADII)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "learning_curves.png", dpi=150)

    Jx, Ct, Cp = example
    fig, ax = plt.subplots(figsize=(6, 3.5))
    b = np.arange(len(Ct))
    ax.bar(b - 0.2, Ct, 0.4, label="exact (ED)")
    ax.bar(b + 0.2, Cp, 0.4, label="ML prediction (N = 160)")
    for i, j in enumerate(Jx):
        ax.text(i, 0.05, f"J={j:.2f}", ha="center", fontsize=7)
    ax.set(xlabel="bond i", ylabel="$C_{i,i+1}$", title="Unseen coupling vector")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "example_prediction.png", dpi=150)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
