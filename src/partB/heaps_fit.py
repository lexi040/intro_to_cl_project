"""
Fits Heaps' law V = k * N^beta to the Heaps curves of the reading orders.

Input: results/heaps/*.npy (made by src/run_b1.py)
Run from the project root: python src/heaps_fit.py
"""

import numpy as np
from scipy.optimize import curve_fit


def heaps_law(N, k, beta):
    """Heaps' law: number of different words after reading N words."""
    return k * N ** beta


# by genre, documents shuffled (10 seeds), all words shuffled
names = ["grouped"]
for seed in range(42, 52):
    names.append(f"random_docs_seed{seed}")
names.append("random_tokens_seed42")

for name in names:
    # column 0: words read (N), column 1: different words seen (V)
    data = np.load(f"results/heaps/{name}.npy")
    N = data[:, 0]
    V = data[:, 1]

    # find the k and beta that fit the points best
    params, _ = curve_fit(heaps_law, N, V)
    k, beta = params
    print(name, "k:", round(k, 2), "beta:", round(beta, 3))