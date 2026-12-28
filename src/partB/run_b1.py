import os
import numpy as np

from src.partB.brown_loader import brown_docs
from src.partB.heaps import heaps
from src.partB.reading_orders import order_grouped, order_random_docs, order_random_tokens

SEED = 42
N_SEEDS = 10          # seeds 42..51 for random docs
OUT_DIR = "results/heaps"

def save_curve(name, xs, ys):
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, f"{name}.npy"), np.column_stack([xs, ys]))

def main():
    docs = brown_docs()

    # (i) grouped by genre
    xs, ys = heaps(order_grouped(docs))
    save_curve("grouped", xs, ys)
    print(f"grouped: {len(xs)} puntos, |V| final={ys[-1]}")

    # (ii) random docs, many seeds
    for s in range(SEED, SEED + N_SEEDS):
        xs, ys = heaps(order_random_docs(docs, s))
        save_curve(f"random_docs_seed{s}", xs, ys)
        print(f"random_docs_seed{s}: {len(xs)} puntos, |V| final={ys[-1]}")

    # (iii) random tokens 
    xs, ys = heaps(order_random_tokens(docs, SEED))
    save_curve(f"random_tokens_seed{SEED}", xs, ys)
    print(f"random_tokens_seed{SEED}: {len(xs)} puntos, |V| final={ys[-1]}")

if __name__ == "__main__":
    main()

## this is the script that loads Brown, generates the three orders, runs heaps() and saves the curves
## the curves are saved in results/heaps/ as .npy