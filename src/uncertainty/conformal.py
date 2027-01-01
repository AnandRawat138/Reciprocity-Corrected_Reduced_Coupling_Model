"""Split-conformal calibration of the goal-oriented indicator.

Score of a geometry g:  s_g = max over iterates k >= 1 with etabar_k <= TAU_MAX of  ebar_k / (etabar_k + KAPPA),
where ebar, etabar are the largest error and indicator over the requested outputs, relative to the largest |S|.
q = the ceil((n+1)(1-alpha))-th smallest calibration score (and at least 1).  For an exchangeable geometry,
P(query accepted by q(etabar+KAPPA) <= tol <= TAU_MAX, but ebar > tol) <= alpha, at any stopping step.
Marginal over geometries; NOT a certified bound for one query and not valid out of distribution."""
import math
import numpy as np
KAPPA, TAU_MAX = 1e-4, 0.1

def quantile(scores, alpha=.1):
    s = np.sort(np.asarray(scores, float)); n = len(s); k = math.ceil((n + 1) * (1 - alpha))
    return max(1., float(s[k - 1])) if k <= n else math.inf
