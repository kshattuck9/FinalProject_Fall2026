"""Final Project Code. Reuse corrected PA08/PA09 kernels with attribution."""
from operator import truth

import numpy as np
import broyden
import bfgs
from model import model, jacobian,objective,gradient,data,TRUTH,START,physical

def fit_exact(t,z,q0):
    """Solve the square noiseless residual system; initialize H0 from jacobian.

    Use Broyden tol=1e-10, max_iter=100, and add njev=1 for initialization.
    Return the PA08 solver dictionary. See problem.md for the contract.
    """
    def f(q):
        return model(q, t)-z
    J0 = jacobian(q0, t)
    H0 = np.linalg.solve(J0, np.eye(J0.shape[0]))
    njev = 1
    result = broyden.solve(
        f,
        q0,
        H0=H0,
        tol=1e-10,
        max_iter=100
    )
    result["njev"] = njev
    return result

def fit_noisy(t,z,q0):
    """Minimize the supplied sum-of-squares objective; tol=1e-8, max_iter=500.

    Return the PA09 solver dictionary, preserving failure status.
    """
    def f(q):
        return objective(q, t, z)
    def g(q):
        return gradient(q, t, z)
    result = bfgs.solve(
        f,
        g,
        q0,
        tol=1e-8,
        max_iter=500
    )
    return result

def diagnostics(q,t,z,truth):
    """Compute residual/objective/gradient, Jacobian singular values/condition,
    relative physical-parameter error, and RMS noiseless prediction error.
    """
    r = model(q, t) - z
    residual_norm = np.linalg.norm(r)
    objective = 0.5 * (r @ r)
    grad = gradient(q, t, z)
    gradient_norm = np.linalg.norm(grad, ord=np.inf)
    J = jacobian(q, t)
    singular_values = np.linalg.svd(J, compute_uv=False)
    condition = singular_values[0] / singular_values[-1]
    p_fit = physical(q)
    p_true = physical(truth)
    parameter_error = (
        np.linalg.norm(p_fit - p_true) / np.linalg.norm(p_true)
    )
    prediction_error = np.sqrt(
        np.mean((model(q, t) - model(truth, t))**2)
    )
    return {
        "residual_norm": residual_norm,
        "objective": objective,
        "gradient_norm": gradient_norm,
        "singular_values": singular_values,
        "condition": condition,
        "parameter_error": parameter_error,
        "prediction_error": prediction_error,
    }

def gradient_check(q,t,z,direction,steps):
    """Normalize direction; return absolute centered-difference errors for steps."""
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    grad = gradient(q, t, z)
    errors = []
    for h in steps:
        phi_plus = objective(q + h * direction, t, z)
        phi_minus = objective(q - h * direction, t, z)
        numerical = (phi_plus - phi_minus) / (2 * h)
        analytical = grad @ direction
        errors.append(abs(numerical - analytical))
    return np.array(errors)

def run_case(T,seed,sigma=.001,q0=None):
    """Fit the supplied 40-point data, then return diagnostics and solver metadata.

    Default q0=START. Required additional keys: T,seed,sigma,status,converged,
    iterations,nfev,ngev,q. Preserve failures in the experimental record.
    """
    t, z = data(T, seed, sigma, 40)
    if q0 is None:
        q0 = START
    result = fit_noisy(t, z, q0)
    q = result["x"]
    diag = diagnostics(q, t, z, TRUTH)
    return {
        **diag,
        "T": T,
        "seed": seed,
        "sigma": sigma,
        "status": result["status"],
        "converged": result["converged"],
        "iterations": result["iterations"],
        "nfev": result["nfev"],
        "ngev": result["ngev"],
        "q": q
    }