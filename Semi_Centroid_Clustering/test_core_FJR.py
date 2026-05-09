import numpy as np
from FJRnew import run_FJR_mixed
from core_mixed_cost import run_core_mixed
n = 4
k = 2

d = np.array([
    [0.0, 3.0, 4.0, 8.0],
    [3.0, 0.0, 1.0, 5.0],
    [4.0, 1.0, 0.0, 4.0],
    [8.0, 5.0, 4.0, 0.0]
])


# Assign first two points to cluster 0, last two to cluster 1
M = np.array([0, 0, 1, 1])

theta = 8
lambda_ = 0.5

C = np.array([1, 2])

alpha1 = run_FJR_mixed(n, k, d, M, theta, lambda_, C)
alpha2 = run_core_mixed(n, k, d, M, theta, lambda_, C)
print("alpha1 =", alpha1)
print("alpha2 =", alpha2)
