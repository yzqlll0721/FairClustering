
import os
import pandas
import requests
import sklearn.cluster
from scipy.cluster.hierarchy import fcluster
from sklearn.cluster import KMeans
from sklearn.preprocessing import scale
from sklearn_extra.cluster import KMedoids
from statistics import mean
import sys
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin_min
from functions import *

def run_experiment(data,k, distance_matrix,dist_function):


    k_means_clustering = KMeans(n_clusters=k).fit(data).labels_
    k_medoids_clustering = KMedoids(n_clusters=k, metric=dist_function, init='k-medoids++').fit(data).labels_

   
    return k_means_clustering, k_medoids_clustering