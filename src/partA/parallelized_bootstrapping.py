"""
litreally just a test ti see if our results are reporductible for the boottsrapping part
but parallelizing the computation becuase it takes too long to run the original script
also some improvements to the original scrpit 
"""

import numpy as np
from concurrent.futures import ProcessPoolExecutor
import argparse

from src.partA.config import OPTIONS, RMAX, N_BOOT, SEED
#defaults for rmax and nBOOT are set in config.py
from src.partA.bootstrap import BASELINES 
#global variable for verses inside each worker process
#each verse is a list of token strings unless workers arent initialized
#sidenote for me there is supposedly no race condition hopefully
_VERSES : list[list[str]] | None = None

def _init_worker(verses: list[list[str]]) -> None:
    """
    Initializes a worker process with the verses data.
    This function is called once per worker process.
    """
    global _VERSES
    _VERSES = verses


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    #i am too lazy to add short flags, could be improved
    parser = argparse.ArgumentParser(
        description="Parallel verse-level bootstrap CIs for Zipf alpha (OLS and MLE)."
    )
    parser.add_argument(
        "corpus",
        nargs="?",
        choices=["real", "baselines"],
        default="real",
        help="Corpus set to run: 'real' (OPTIONS) or 'baselines' (default: real).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=N_BOOT,
        help=f"Number of bootstrap replicates per (language, scheme) (default: {N_BOOT}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: min(cpu_count, 8)).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Root RNG seed for SeedSequence (default: {SEED}).",
    )
    parser.add_argument(
        "--rmax",
        type=int,
        default=RMAX,
        help=f"Top-rank cutoff for OLS alpha (default: {RMAX}).",
    )
    parser.add_argument(
        "--fixed-xmin",
        action="store_true",
        help="Hold xmin fixed at the full-corpus MLE estimate during MLE bootstrap.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output CSV filename inside CACHE_DIR (optional).",
    )
    return parser.parse_args(argv)

#what s left to do is define bootstrap func, mle and ls and define streams for replication purposes



