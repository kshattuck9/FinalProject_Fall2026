"""PA08: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import circle, circle_jacobian, newton

def good_update(H,s,y,breakdown_tol=1e-14):
    """Inverse of Broyden's good Jacobian update, or None on relative breakdown.

    Do not mutate H, s, or y. The denominator test is specified in problem.md.
    """
    v = H @ y
    norm_s = np.sqrt(np.sum(s**2))
    norm_v = np.sqrt(np.sum(v**2))
    scale = norm_s * norm_v
    if scale == 0 or abs(s @ v) <= breakdown_tol * scale:
        return None
    numerator = np.outer(s - v, s @ H)
    return H + numerator / (s @ v)

def solve(F,x0,H0,tol=1e-10,max_iter=60,breakdown_tol=1e-14):
    """Return x, residual, status, converged, iterations, nfev, and history.

    Evaluate the initial residual. Each accepted trial costs one additional F.
    Check residual convergence before attempting the next update. H0 is supplied.
    """
    x = np.array(x0, dtype=float, copy=True)
    H = np.array(H0, dtype=float, copy=True)
    Fx = np.asarray(F(x), dtype=float)
    nfev = 1
    residual_norm = np.max(np.abs(Fx))
    history = [{
        "iteration": 0,
        "residual": residual_norm,
        "step": 0.0
    }]
    if not np.all(np.isfinite(Fx)):
        status = "nonfinite"
    elif residual_norm <= tol:
        status = "converged"
    elif max_iter == 0:
        status = "max_iter"
    else:
        status = None
    iterations = 0
    while status is None and iterations < max_iter:
        s = -(H @ Fx)
        x_new = x + s
        Fx_new = np.asarray(F(x_new), dtype=float)
        nfev += 1
        iterations += 1
        residual_norm = np.max(np.abs(Fx_new))
        history.append({
            "iteration": iterations,
            "residual": residual_norm,
            "step": np.max(np.abs(s))
        })
        if not np.all(np.isfinite(Fx_new)):
            status = "nonfinite"
            x = x_new
            Fx = Fx_new
            break
        if residual_norm <= tol:
            status = "converged"
            x = x_new
            Fx = Fx_new
            break
        if iterations == max_iter:
            status = "max_iter"
            x = x_new
            Fx = Fx_new
            break
        y = Fx_new - Fx
        H_new = good_update(H, s, y, breakdown_tol)
        if H_new is None:
            status = "breakdown"
            x = x_new
            Fx = Fx_new
            break
        H = H_new
        x = x_new
        Fx = Fx_new
    return {
        "x": x,
        "residual": Fx,
        "status": status,
        "converged": status == "converged",
        "iterations": iterations,
        "nfev": nfev,
        "history": history
    }

def experiment():
    """Return {'broyden': result, 'newton': result} on the circle example.

    Use x0=(.5,.5), H0=solve(J(x0),I), tol=1e-10, max_iter=60.
    Add njev=1 to the Broyden result for its initialization. Newton is supplied.
    """
    x0 = np.array([0.5, 0.5])
    H0 = np.linalg.solve(circle_jacobian(x0), np.eye(2))
    broyden_result = solve(circle, x0, H0)
    broyden_result["njev"] = 1
    newton_result = newton(circle, circle_jacobian, x0)
    return {
        "broyden": broyden_result,
        "newton": newton_result
    }
