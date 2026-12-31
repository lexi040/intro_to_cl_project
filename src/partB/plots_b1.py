# B1: graph for the three reading orders (Heaps' curves in loglog).
# The curves are grouped by genre, random docs (seed 42), and
# random tokens (seed 42).

import os
import numpy as np
import matplotlib.pyplot as plt
from src.partB.brown_loader import brown_docs, brown_genres

# output folder for B1 figures
OUT_DIR = "figures/b1"

# Routes of the curves (each .npy is a matrix N×2: column 0 = N, column 1 = |V|)
CURVES = {
    "grouped (by genre)": "results/heaps/grouped.npy",
    "random docs (seed 42)": "results/heaps/random_docs_seed42.npy",
    "random tokens (seed 42)": "results/heaps/random_tokens_seed42.npy",
}


def load_curve(path):
    """Read a .npy of a Heaps curve and returns (N, |V|)."""
    arr = np.load(path)
    return arr[:, 0], arr[:, 1]   # column 0 = N, column 1 = |V|


def genre_boundaries():
    """Return the N positions where the genre changes in the grouped curve.
    Since brown_docs() is ordered by genre, we accumulate len(doc) and mark
    the token where a new genre starts."""
    docs = brown_docs()
    genres = brown_genres()
    boundaries = []
    total = 0
    # walk docs and genres in parallel, accumulating token counts
    for i, (doc, g) in enumerate(zip(docs, genres)):
        total += len(doc)
        # if it is the last document or the genre changes in the next one, mark the boundary
        if i == len(docs) - 1 or genres[i + 1] != g:
            boundaries.append(total)
    return boundaries


def plot_three_orders():
    """Plot the three reading orders (grouped, random docs, random tokens) in loglog."""
    plt.figure(figsize=(8, 6))

    # one curve per reading order, all on the same loglog axes
    for label, path in CURVES.items():
        xs, ys = load_curve(path)
        # log-log: both axes in logarithmic scale
        plt.loglog(xs, ys, label=label)

    plt.xlabel("N (tokens read)")
    plt.ylabel("|V| (distinct types)")
    plt.title("Heaps curves: three reading orders")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "heaps_three_orders.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"saved {out_path}")


def plot_grouped_with_rate():
    """Grouped curve with genre boundaries on top and new-type rate below."""
    xs, ys = load_curve("results/heaps/grouped.npy")
    boundaries = genre_boundaries()

    # new types per 1,000-token block: diff(ys)
    # note: the last block is 716 tokens (not 1,000), so the last value is smaller
    rate = np.diff(ys)
    rate_x = xs[1:]   # the diff value corresponds to the block that ends at xs[1:]

    # two stacked panels sharing the N axis (top: curve, bottom: rate)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 7),
                                   gridspec_kw={"height_ratios": [3, 1]})

    # top: grouped curve in loglog
    ax1.loglog(xs, ys, label="grouped (by genre)", color="C0")
    # vertical gray lines at each genre boundary
    for b in boundaries:
        ax1.axvline(b, color="gray", alpha=0.3, linewidth=0.8)
    ax1.set_ylabel("|V| (distinct types)")
    ax1.set_title("Grouped curve with genre boundaries and new-type rate")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # bottom: new-type rate
    ax2.plot(rate_x, rate, color="C1")
    ax2.set_xscale("log")
    ax2.set_xlabel("N (tokens read)")
    ax2.set_ylabel("new types / 1,000 tokens")
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "grouped_genre_boundaries_rate.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # first figure: the three reading orders
    plot_three_orders()

    # second figure: grouped curve with genre boundaries and new-type rate
    plot_grouped_with_rate()


if __name__ == "__main__":
    main()