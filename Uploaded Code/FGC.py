import numpy as np
import math 

def run_FGC(n, k, d):
    M=np.zeros(n)-1
    d_local= np.copy(d)
    l =  math.ceil(n/k)
    r=0
    while (True):
    # Find the fist cluster
        smallest_row_index = np.argmin(np.partition(d_local, l-1, axis=1)[:, l-1])
        smallest_row = d_local[smallest_row_index]
        value = max(np.sort(smallest_row)[:l])
        if value== np.inf:
            break
        cluster = np.argsort(smallest_row)[:l]
        for i in cluster:
            M[i]=r

        for i in range(n):
            for j in cluster:
                d_local[i][j]= np.inf
        for j in cluster:
            for i in range(n):
                d_local[j][i] = np.inf   
        r=r+1
    M=[r if element == -1 else element for element in M]     
    return M

