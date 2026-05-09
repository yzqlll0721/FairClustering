import os
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import math
import time

from FGC_center_included import run_FGC_CR
from Semi_ball_growing import refine_FGC_assignments

# ---- Load Pima Diabetes data ----
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, 'pimaDiabetes.csv')
df = pd.read_csv(file_path)
data = df.values.astype(float)  # All features are numeric
n = data.shape[0]

# ---- Parameter definitions ----
k = 15
theta_ = 4
lambda_ = 0.5
dist_function = 'euclidean'

# ---- Compute distance matrix ----
distance_vector = pdist(data, metric=dist_function)
distance_matrix = squareform(distance_vector)

# ---- Compute c0 ----
q = math.sqrt(-11 * lambda_**2 + 2 * lambda_ + 13) / 6 + (5 * lambda_ - 1) / 6
c0 = q / lambda_

# ---- Run run_FGC_CR ----
start_time = time.time()
GC_M, GC_C, GC_R = run_FGC_CR(n, k, distance_matrix)
end_time = time.time()
print(f"Greedy Capture on Diabetes runtime: {end_time - start_time:.4f} seconds")

# ---- Run refine_FGC_assignments ----
start_time = time.time()
new_GC_M = refine_FGC_assignments(n, k, distance_matrix, GC_M, GC_C, GC_R, lambda_, c0)
end_time = time.time()
print(f"Re-assignment (semi-ball) runtime: {end_time - start_time:.4f} seconds")

# ---- Check output results ----
#print("GC_M sample output:", GC_M[:10])   # Show only first 10 assignment results
#print("new_GC_M sample output:", new_GC_M[:10])
exit()