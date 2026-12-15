"""Kernel ridge regression models that map couplings J to predicted correlations.

* rbf       : Gaussian kernel on the full coupling vector.
* dirichlet : sum over coordinates of a Dirichlet kernel, the kind of kernel used in
              Huang et al., Science 377, eabk3333 (2022).
* local     : one model per bond, fed only the couplings within distance r of that bond.
              This uses the geometric locality idea of Lewis, Huang et al.,
              Nat. Commun. 15, 895 (2024): a nearby correlation depends mostly on
              nearby couplings, so far fewer samples are needed.
Hyperparameters are chosen by 5-fold cross-validation on the training set only.
"""
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV


def dirichlet_kernel(X, Y, cutoff: int = 5):
    d = X[:, None, :] - Y[None, :, :]
    k = np.arange(-cutoff, cutoff + 1)
    return np.cos(np.pi * d[..., None] * k / 2.0).sum(axis=(-1, -2))


def _fit(X, y, kernel):
    if kernel == "rbf":
        grid = {"alpha": [1e-3, 1e-2, 1e-1, 1], "gamma": [0.05, 0.2, 0.5, 1.0]}
        est = KernelRidge(kernel="rbf")
    else:
        grid = {"alpha": [1e-2, 1e-1, 1, 10]}
        est = KernelRidge(kernel="precomputed")
        X = dirichlet_kernel(X, X)
    cv = min(5, len(y))
    return GridSearchCV(est, grid, cv=cv, scoring="neg_mean_squared_error").fit(X, y).best_estimator_


class GlobalModel:
    def __init__(self, kernel="rbf"):
        self.kernel = kernel

    def fit(self, J, C):
        self.J = J
        self.models = [_fit(J, C[:, b], self.kernel) for b in range(C.shape[1])]
        return self

    def predict(self, J):
        X = J if self.kernel == "rbf" else dirichlet_kernel(J, self.J)
        return np.stack([m.predict(X) for m in self.models], axis=1)


class LocalModel:
    """Predict the correlation on bond b (qubits b, b+1) from J[b-r : b+r+1]."""

    def __init__(self, radius=1):
        self.r = radius

    def _window(self, J, b):
        lo, hi = max(0, b - self.r), min(J.shape[1], b + self.r + 1)
        return J[:, lo:hi]

    def fit(self, J, C):
        self.models = [_fit(self._window(J, b), C[:, b], "rbf") for b in range(C.shape[1])]
        return self

    def predict(self, J):
        return np.stack([m.predict(self._window(J, b)) for b, m in enumerate(self.models)], axis=1)
