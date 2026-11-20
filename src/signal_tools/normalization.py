import numpy as np

def normalize_log_zscore(p):
    p = np.log10(np.array(p) + 1e-30)
    return (p - p.mean()) / (p.std() + 1e-12)