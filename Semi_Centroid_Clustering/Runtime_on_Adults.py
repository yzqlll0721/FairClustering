import os
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import math
import time
from sklearn_extra.cluster import KMedoids

from FGC_center_included import run_FGC_CR
from Semi_ball_growing import refine_FGC_assignments
from sklearn.cluster import KMeans

# ---- Load Adults dataset ----
file_path = os.path.join('census+income', 'adult.data')
df = pd.read_csv(file_path, header=None, sep=',', skip_blank_lines=True)
# Convert categorical features to numeric using one-hot encoding
data = pd.get_dummies(df, dummy_na=False).values.astype(float)
n = data.shape[0]

# ---- Parameter definitions ----
k = 15
theta_ = 4
lambda_ = 0.5
dist_function = 'euclidean'


# ---- Compute c0 ----
q = math.sqrt(-11 * lambda_**2 + 2 * lambda_ + 13) / 6 + (5 * lambda_ - 1) / 6
c0 = q / lambda_


# ---- Check output results ----
# Loop over sample sizes that are powers of two times 100, up to 48842
max_size = n
power = 0
while True:
    sample_size = 100 * 2**power
    if sample_size > max_size:
        break
    # Randomly sample without replacement
    idx = np.random.choice(n, sample_size, replace=False)
    data_sample = data[idx]
    distance_vector_sample = pdist(data_sample, metric=dist_function)
    distance_matrix_sample = squareform(distance_vector_sample)
    # Run run_FGC_CR
    start_time = time.time()
    GC_M_sample, GC_C_sample, GC_R_sample = run_FGC_CR(sample_size, k, distance_matrix_sample)
    end_time = time.time()
    print(f"Greedy Capture on Adults (sample size {sample_size}) runtime: {end_time - start_time:.4f} seconds")
    # Run refine_FGC_assignments
    start_time = time.time()
    new_GC_M_sample = refine_FGC_assignments(sample_size, k, distance_matrix_sample, GC_M_sample, GC_C_sample, GC_R_sample, lambda_, c0)
    end_time = time.time()
    print(f"Re-assignment (semi-ball) (sample size {sample_size}) runtime: {end_time - start_time:.4f} seconds")
    # Run KMeans for comparison
    start_time = time.time()
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=0)
    kmeans.fit(data_sample)
    end_time = time.time()
    print(f"KMeans (sample size {sample_size}) runtime: {end_time - start_time:.4f} seconds")
    # Run KMedoids for comparison
    start_time = time.time()
    kmedoids = KMedoids(n_clusters=k, random_state=0)
    kmedoids.fit(data_sample)
    end_time = time.time()
    print(f"KMedoids (sample size {sample_size}) runtime: {end_time - start_time:.4f} seconds")
    power += 1

exit()