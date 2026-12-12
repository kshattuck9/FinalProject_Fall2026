import numpy as np
from scipy.optimize import least_squares
from model import data, model, jacobian, START
import project

for T in (0.2, 1.0, 4.0):
    t, z = data(T=T, seed=589)
    q_bfgs = project.fit_noisy(t, z, START)["x"]
    result = least_squares(
        lambda q: model(q, t) - z,
        START,
        jac=lambda q: jacobian(q, t)
    )
    print(f"\nT = {T}")
    print("Parameter difference:",
          np.linalg.norm(q_bfgs - result.x))
    print("Residual norm difference:",
          abs(np.linalg.norm(model(q_bfgs, t) - z)
              - np.linalg.norm(model(result.x, t) - z)))