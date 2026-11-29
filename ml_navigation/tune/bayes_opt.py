"""Bayesian optimization with a Gaussian-process surrogate.

maximize(f, bounds) evaluates f at a space-filling set of starting points,
then repeatedly fits a Gaussian process to everything seen so far and
evaluates f where expected improvement is highest. f may be slow (here, a
batch of simulated robot runs), so it is called as few times as possible.
"""

import numpy as np
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import warnings


def maximize(f, bounds, n_init=12, n_iter=40, seed=0, n_candidates=4000,
             verbose=False):
    """Finds parameters that maximize f.

    Args:
        f: Function from a parameter vector (numpy array) to a score.
        bounds: List of (low, high) per parameter.
        n_init: Evaluations at Sobol-sampled starting points.
        n_iter: Evaluations chosen by expected improvement.
        seed: Random seed.
        n_candidates: Random points scored by expected improvement per step.

    Returns:
        dict: best_x, best_y, X (all points tried), y (all scores).
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    low, high = bounds[:, 0], bounds[:, 1]
    dim = len(bounds)

    def scale(unit):
        return low + unit * (high - low)

    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    unit_X = sampler.random(n_init)
    y = [float(f(scale(u))) for u in unit_X]
    unit_X = list(unit_X)
    if verbose:
        print(f"  initial best {max(y):.4f}")

    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(dim) * 0.3,
                       length_scale_bounds=(0.03, 3.0), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))

    for i in range(n_iter):
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      n_restarts_optimizer=2,
                                      random_state=int(rng.integers(1 << 30)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(np.array(unit_X), np.array(y))

        # Candidates: uniform random plus small perturbations of the best few.
        cand = rng.random((n_candidates, dim))
        best_idx = np.argsort(y)[-3:]
        local = [np.clip(unit_X[j] + rng.normal(0, 0.05, (n_candidates // 6, dim)),
                         0, 1) for j in best_idx]
        cand = np.vstack([cand] + local)

        mu, sd = gp.predict(cand, return_std=True)
        improve = mu - max(y) - 0.01 * np.std(y)
        z = improve / np.maximum(sd, 1e-9)
        ei = improve * norm.cdf(z) + sd * norm.pdf(z)
        pick = cand[int(np.argmax(ei))]

        unit_X.append(pick)
        y.append(float(f(scale(pick))))
        if verbose and (i + 1) % 10 == 0:
            print(f"  iter {i + 1}: best {max(y):.4f}")

    best = int(np.argmax(y))
    return {"best_x": scale(unit_X[best]), "best_y": y[best],
            "X": np.array([scale(u) for u in unit_X]), "y": np.array(y)}
