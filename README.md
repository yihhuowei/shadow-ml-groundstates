# Learning ground-state correlations from classical shadows

> **AI-assisted self-study reproduction.** Most of the code, figures and text here were written by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

A small, fully reproducible version of the setting in
Huang, Kueng, Torlai, Albert & Preskill, *Provably efficient machine learning for quantum many-body problems*, Science 377 (2022).

Ground states of the 1D Heisenberg chain with random couplings

$$H(\mathbf J)=\sum_{i} J_i\,(X_iX_{i+1}+Y_iY_{i+1}+Z_iZ_{i+1}),\qquad J_i\sim U[0,2]$$

are prepared by exact diagonalization (8 qubits). Each training state is measured only through **randomized single-qubit Pauli measurements**, the classical-shadow protocol of Huang, Kueng & Preskill (2020). A classical regressor then predicts the nearest-neighbour correlations $C_{i,i+1}=\tfrac13\langle \vec\sigma_i\cdot\vec\sigma_{i+1}\rangle$ for **coupling vectors it has never seen**, and the predictions are scored against exact values.

The questions:

1. How many training states and shots are needed?
2. Does a model that only looks at nearby couplings, following the geometric-locality idea of Lewis, Huang et al., Nat. Commun. 15, 895 (2024), do better? How local is "local" here?
3. What happens with readout errors, and does a simple calibration (robust shadows, Chen et al., PRX Quantum 2021) fix it?

## Results

![learning curves](figures/learning_curves.png)

Test RMSE on 100 unseen coupling vectors, mean ± std over 3 random seeds, 500 shots per training state. Every number below is read from [`results/summary.json`](results/summary.json).

| training states N | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|
| predict training mean | 0.309 | 0.297 | 0.295 | 0.292 | 0.291 |
| global Dirichlet kernel | 0.326 | 0.252 | 0.196 | 0.151 | 0.131 |
| global RBF kernel | 0.207 | 0.154 | 0.130 | 0.107 | **0.090** |
| local model, r = 2 | **0.175** | **0.142** | **0.121** | **0.103** | 0.092 |

What the runs show:

* **Locality helps most when data is scarce.** With 10–40 training states the local model beats the global kernels. By N = 160 the global RBF model catches up. With only 7 couplings in an 8-qubit chain, the global input is not yet high-dimensional enough for locality to dominate. The gap should widen for longer chains.
* **The radius matters.** At r = 1, using only the bond and its two neighbours, the error is 0.138. At r = 2–3 it drops to about 0.100, and at r = 6 it rises again to 0.107 (right panel). In these random-singlet-like ground states a bond's correlation depends on couplings about two bonds away, but not on the whole chain.
* **Shot noise is not the bottleneck past ~500 shots.** A single 500-shot label has RMSE 0.073, yet the trained model reaches about 0.10 on unseen states. Going from 500 to 1000 shots barely changes the test error (0.103 → 0.102).

  [![Shot noise on bond (0, 1)](figures/shot_noise.png)](experiments/shot_noise.py)

* **Readout errors bias the labels, and calibration fixes it.** With a 5% bit-flip rate, every two-body correlation shrinks by $(1-2q)^2\approx0.81$, and the error stalls at 0.163. Dividing by a shrink factor measured on the $|0\cdots0\rangle$ state brings it back to 0.097, close to the noiseless 0.092.

![example](figures/example_prediction.png)

## Code

```
shadowml/hamiltonian.py   sparse Heisenberg Hamiltonian, ground state (Lanczos), exact correlations
shadowml/shadows.py       random Pauli measurements, shadow estimators, readout noise + calibration
shadowml/models.py        kernel ridge models: global RBF, Dirichlet kernel, local windows
experiments/run_all.py    regenerates every figure and results/summary.json (~1.5 min on a laptop)
tests/                    checks: singlet energy, unbiased shadow estimates, calibration
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py
```

Measurement sampling is vectorized: for a batch of T shots the state is stored as a `(T, 2, …, 2)` tensor, and each shot's basis rotation is applied with one `einsum` per qubit.

## Limitations and next steps

* 8 qubits is small enough for exact diagonalization but too small to show the asymptotic sample-complexity separation proved in the papers. The next step is DMRG ground states (e.g. via `quimb`) for 20–50 sites, where the local model's advantage should grow.
* Hyperparameters are picked by 5-fold cross-validation on the training set only; the test set is never used for tuning. The radius sweep is reported as an ablation, not used to pick r after the fact.
* Readout noise here is symmetric and uncorrelated. Gate noise during state preparation (e.g. depolarizing channels on a shallow circuit) would be a more realistic test.

## References

1. H.-Y. Huang, R. Kueng, J. Preskill, *Predicting many properties of a quantum system from very few measurements*, Nat. Phys. 16, 1050 (2020).
2. H.-Y. Huang, R. Kueng, G. Torlai, V. V. Albert, J. Preskill, *Provably efficient machine learning for quantum many-body problems*, Science 377, eabk3333 (2022).
3. L. Lewis, H.-Y. Huang, V. T. Tran, S. Lehner, R. Kueng, J. Preskill, *Improved machine learning algorithm for predicting ground state properties*, Nat. Commun. 15, 895 (2024).
4. S. Chen, W. Yu, P. Zeng, S. T. Flammia, *Robust shadow estimation*, PRX Quantum 2, 030348 (2021).
