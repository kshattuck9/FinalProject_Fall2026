"""PA09: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import (strong_wolfe, steepest_descent, quadratic, quadratic_gradient,
                     rosenbrock, rosenbrock_gradient)

def inverse_update(H,s,y,curvature_tol=1e-12):
    """Return inverse BFGS, or a copy of H if the relative curvature test fails.

    Do not mutate inputs. Use the formula and skip criterion in problem.md.
    """
    ys = y @ s
    scale = np.linalg.norm(y, 2) * np.linalg.norm(s, 2)
    if scale == 0 or ys <= curvature_tol * scale:
        return H.copy()
    rho = 1.0 / ys
    V = np.eye(H.shape[0]) - rho * np.outer(s, y)
    return V @ H @ V.T + rho * np.outer(s, s)

def solve(f,g,x0,H0=None,tol=1e-8,max_iter=200,line_search=strong_wolfe,curvature_tol=1e-12):
    """Integrate inverse BFGS with the supplied line search.

    Return x, objective, gradient, status, converged, iterations, nfev, ngev,
    and history. Count all f/g calls, including those inside line_search.
    H0 defaults to I. Check convergence initially and after accepted steps.
    Use the callable passed in line_search; tests also supply a failure stub.
    """
    x = np.array(x0, dtype=float, copy=True)
    if H0 is None:
        H = np.eye(len(x))
    else:
        H = np.array(H0, dtype=float, copy=True)
    nfev = 0
    ngev = 0
    def f_counted(x):
        nonlocal nfev
        nfev += 1
        return f(x)
    def g_counted(x):
        nonlocal ngev
        ngev += 1
        return g(x)
    fx = f_counted(x)
    gx = g_counted(x)
    history = [{
        "iteration": 0,
        "objective": fx,
        "gradient_norm": np.linalg.norm(gx, np.inf),
        "step": 0.0,
        "curvature": None,
        "skipped": False
    }]
    iterations = 0
    def result(status):
        return {
            "x": x.copy(),
            "objective": fx,
            "gradient": gx.copy(),
            "status": status,
            "converged": status == "converged",
            "iterations": iterations,
            "nfev": nfev,
            "ngev": ngev,
            "history": history
        }
    if not (np.isfinite(fx) and np.all(np.isfinite(gx))
            and np.all(np.isfinite(x)) and np.all(np.isfinite(H))):
        return result("nonfinite")
    if np.linalg.norm(gx, np.inf) <= tol:
        return result("converged")
    while iterations < max_iter:
        p = -H @ gx
        if not np.all(np.isfinite(p)):
            return result("nonfinite")
        if gx @ p >= 0:
            return result("not_descent")
        alpha = line_search(
            f_counted, g_counted, x, p, fx, gx
        )
        if alpha is None:
            return result("line_search_failed")
        x_new = x + alpha * p
        fx_new = f_counted(x_new)
        gx_new = g_counted(x_new)
        if (not np.all(np.isfinite(x_new))
                or not np.isfinite(fx_new)
                or not np.all(np.isfinite(gx_new))):
            x = x_new
            fx = fx_new
            gx = gx_new
            return result("nonfinite")
        s = x_new - x
        y = gx_new - gx
        ys = y @ s
        scale = np.linalg.norm(y, 2) * np.linalg.norm(s, 2)
        skipped = (scale == 0 or ys <= curvature_tol * scale)
        H = inverse_update(H, s, y, curvature_tol)
        x = x_new
        fx = fx_new
        gx = gx_new
        iterations += 1
        history.append({
            "iteration": iterations,
            "objective": fx,
            "gradient_norm": np.linalg.norm(gx, np.inf),
            "step": np.linalg.norm(s, np.inf),
            "curvature": ys,
            "skipped": skipped
        })
        if np.linalg.norm(gx, np.inf) <= tol:
            return result("converged")
    return result("max_iter")

def experiment():
    """Return quadratic and rosenbrock dictionaries, each with bfgs and steepest.

    Starts: (2,-1) for quadratic, (-1.2,1) for Rosenbrock.
    Use tol=1e-8 and max_iter=200 for both methods. Steepest descent is supplied.
    Keep failure results: exhausting 200 steps is valid evidence, not a zero.
    """
    results = {}
    tol = 1e-8
    max_iter = 200
    x0_quad = np.array([2.0, -1.0])
    results["quadratic"] = {
        "bfgs": solve(
            quadratic,
            quadratic_gradient,
            x0_quad,
            tol=tol,
            max_iter=max_iter
        ),
        "steepest": steepest_descent(
            quadratic,
            quadratic_gradient,
            x0_quad,
            tol=tol,
            max_iter=max_iter
        )
    }
    x0_rosen = np.array([-1.2, 1.0])
    results["rosenbrock"] = {
        "bfgs": solve(
            rosenbrock,
            rosenbrock_gradient,
            x0_rosen,
            tol=tol,
            max_iter=max_iter
        ),
        "steepest": steepest_descent(
            rosenbrock,
            rosenbrock_gradient,
            x0_rosen,
            tol=tol,
            max_iter=max_iter
        )
    }
    return results