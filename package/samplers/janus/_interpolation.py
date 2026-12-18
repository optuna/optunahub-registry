"""A bounded Gauss-Newton step from recent scalar observations."""

from __future__ import annotations

import numpy as np


def _quadratic(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit g.T z + z.T H z / 2, minimizing the correction to isotropic curvature."""
    n, d = z.shape
    gram = z @ z.T
    trend = np.column_stack((z, 0.5 * np.diag(gram)))
    # One equation per observation plus d + 1 trend constraints.
    system = np.zeros((n + d + 1, n + d + 1))
    system[:n, :n] = 0.5 * gram**2
    system[:n, n:] = trend
    system[n:, :n] = trend.T
    coeff = np.linalg.solve(system, np.r_[y, np.zeros(d + 1)])
    g = coeff[n:-1]
    h = z.T @ (coeff[:n, None] * z) + coeff[-1] * np.eye(d)
    h = (h + h.T) / 2
    error = z @ g + 0.5 * np.sum((z @ h) * z, axis=1) - y
    if np.max(np.abs(error)) > 1e-6:
        raise np.linalg.LinAlgError("Unstable quadratic interpolation")
    return g, h


def scalar_proposal(points: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Return a single proposal, or leave the slot to CMA-ES if the fit is unreliable."""
    n, d = points.shape
    if n < d + 2 or not np.isfinite(points).all() or not np.isfinite(scores).all():
        return None

    best = np.argmin(scores)
    center = points[best]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            delta = points - center
            distance = np.sum(delta**2, axis=1)
            order = np.argsort(distance, kind="stable")
            # The center fixes the constant term of the local quadratic.
            idx = order[distance[order] > 0][: d * (d + 3) // 2]
            if len(idx) < d + 1:
                return None
            dx = delta[idx]
            df = scores[idx] - scores[best]
            scale = df.max()
            if scale <= 0:
                return None

            centered = dx - dx.mean(axis=0)
            basis = np.linalg.cholesky(centered.T @ centered / len(dx))
            z = np.linalg.solve(basis, dx.T).T
            g, h = _quadratic(z, df / scale)
            values, vectors = np.linalg.eigh(h)
            keep = values > max(1e-12, 1e-10 * np.max(np.abs(values)))
            if not keep.any():
                return None

            # Each retained direction gives a signed component of ||r + J z||^2.
            axes = vectors[:, keep].T
            root = np.sqrt(values[keep] / 2)
            jac = root[:, None] * axes
            residual = (axes @ g) / (2 * root)
            if not np.isfinite(scores[best] - scale * (residual @ residual)):
                return None
            # Orthogonal rows of J allow a diagonal damped solve.
            weights = np.sum(jac**2, axis=1)
            step = -jac.T @ (residual / (weights + 1e-6 * weights.max()))
            size = np.linalg.norm(step)
            if not np.isfinite(size) or size < 1e-12:
                return None
            step *= min(1.0, np.sqrt(d) / size)
            result = center + basis @ step
            if np.isfinite(result).all() and not np.array_equal(result, center):
                return result
    except (np.linalg.LinAlgError, FloatingPointError):
        return None
    return None
