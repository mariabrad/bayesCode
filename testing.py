import sys
sys.path.insert(0, "/Users/mb4725/Documents/GitHub/bayesCode")

import numpy as np
from scipy.optimize import minimize
from src.signal_models import DTDModel

# Your model on a tiny grid: Diso in {1, 2}, Ddel in {0, 0.8}
model = DTDModel(Disomin=1, Disomax=2, nDiso=2, Ddelmin=-0.5, Ddelmax=0.8, nDdel=2)
print("grid (Diso, Ddel):", list(zip(model.Diso, model.Ddel)))

# Measurements: b = 0..3, once with beta = 0 and once with beta = 1
acq = {
    "b":    np.array([0, 1, 2, 3, 0, 1, 2, 3]),
    "beta": np.array([0, 0, 0, 0, 1, 1, 1, 1]),
    "TE":   np.zeros(8),          # TE = 0 so the T2 factor is 1
}
A = model.A(acq)

# The true answer: 60% in (1, 0.8) and 40% in (2, 0)
f_true = np.array([0, 0.6, 0.4, 0])
y = A @ f_true

# Find f >= 0 that makes A @ f close to y, starting from a flat guess
error = lambda f: np.sum((A @ f - y) ** 2)
start = np.full(A.shape[1], 1 / A.shape[1])
result = minimize(error, start, bounds=[(0, None)] * A.shape[1])

print("true:  ", f_true)
print("start: ", start)
print("fitted:", result.x.round(3))

f_fit = result.x
print("\n Diso   Ddel   true   fitted")
for Diso, Ddel, t, f in zip(model.Diso, model.Ddel, f_true, f_fit):
    print(f"{Diso:5.2f} {Ddel:6.2f} {t:6.2f} {f:8.3f}")

# one Ddel number: the weighted average over the grid
print("\nmean Ddel  true:", np.sum(f_true * model.Ddel) / f_true.sum())
print("mean Ddel  fit: ", np.sum(f_fit * model.Ddel) / f_fit.sum())