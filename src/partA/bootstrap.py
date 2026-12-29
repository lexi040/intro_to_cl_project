"""
A3 bootstrap: confidence intervals for the Zipf exponent alpha.

Idea: we resample the verses with replacement (some verses appear several
times, some not at all) to build many slightly different versions of the
corpus. We compute alpha on each version. The spread of these alphas shows
how stable our alpha estimate is.

The fit function is passed as a parameter, so the same bootstrap works for
both alpha methods: least squares (ls_fit) and MLE (mle_fit).

Run from the project root:
    python3 -m src.partA.bootstrap             -> real texts     -> cache/bootstrap_alpha.csv
    python3 -m src.partA.bootstrap baselines    -> baseline texts -> cache/bootstrap_baselines.csv
"""

import random
import sys
import numpy as np
import csv
import powerlaw
from src.partA.mle_alpha import mle_alpha
from src.partA.config import SEED, LANGUAGES, OPTIONS, CACHE_DIR
from src.partA.cache_io import load_tokens
from collections import Counter
from src.partA.analysis import ls_alpha

# Number of top ranks used for the least squares fit.
# 500 keeps every language x tokenization out of the noisy rare-word tail
# (see figures/rmax_comparison_en.png and Clauset et al. 2009).
RMAX = 500

# Baseline texts: bigram (Öykü) and random typing (Ani), same tokenizations
BASELINES = ([f"bigram_{s}" for s in ["spacy", "xlmr", "bpe2000", "bpe8000", "bpe32000"]]
             + [f"random_{s}" for s in OPTIONS])

#a resampled verse list wont have the exact same token count as the original corpus which can shift counts, xmin and mle_fit
def resample(verses):
    """
    Draws verses at random, with replacement (one bootstrap sample).

    Args:
        verses: list of verses, each verse is a list of tokens.

    Returns:
        A new list of verses of the same size. Some verses can appear
        more than once, some can be missing.
    """
    random_verses = random.choices(verses, k=len(verses))
    return random_verses


def ls_fit(verses):
    """
    Computes alpha with least squares (Lexi's ls_alpha) from a list of verses.

    ls_alpha expects sorted token counts, not verses, so this function
    flattens the verses into one token list and sorts the counts first.

    Args:
        verses: list of verses, each verse is a list of tokens.

    Returns:
        alpha as a float.
    """
    # flatten the verses into one list of tokens
    tokens = []
    for verse in verses:
        for t in verse:
            tokens.append(t)
    # count and sort the tokens, then fit alpha on the log-log curve
    return ls_alpha(sorted(Counter(tokens).values(), reverse=True), rmax=RMAX)


def mle_fit(verses):
    """
    Computes alpha with MLE (same method as Ani's mle_alpha) from a list of verses.

    Ani's mle_alpha reads the cache file itself, but the bootstrap needs to
    pass resampled verses, so this function does the same fit on any verses.
    xmin is chosen again on every call, so its uncertainty is part of the CI.

    Args:
        verses: list of verses, each verse is a list of tokens.

    Returns:
        alpha as a float.
    """
    # flatten the verses and count how many times each token appears
    tokens = [t for verse in verses for t in verse]
    counts = list(Counter(tokens).values())
    # MLE fit on integer counts, xmin chosen automatically
    fit = powerlaw.Fit(counts, discrete=True, verbose=False)
    # convert the power-law exponent gamma to the Zipf exponent alpha
    return 1 / (fit.power_law.alpha - 1)


def bootstrap_alpha(verses, fit_fn, n_boot=1000):
    """
    Bootstrap 95% confidence interval for alpha.

    Args:
        verses: list of verses, each verse is a list of tokens.
        fit_fn: function that takes verses and returns alpha (ls_fit or mle_fit).
        n_boot: number of bootstrap samples. Default 1000.

    Returns:
        [lower, upper]: the 2.5th and 97.5th percentiles of the bootstrap alphas.
    """
    alphas = []
    # build n_boot resampled corpora and compute alpha on each one
    for i in range(n_boot):
        sample = resample(verses)
        alphas.append(fit_fn(sample))
    # 95% confidence interval: drop the lowest 2.5% and highest 2.5% of the
    # bootstrap alphas. 95% is the conventional choice in most scientific work.
    return np.percentile(alphas, [2.5, 97.5])



if __name__ == "__main__":
    N_BOOT = 1000
    rows = []

    # "python src/bootstrap.py" runs the real texts,
    # "python src/bootstrap.py baselines" runs the baseline texts
    if len(sys.argv) > 1 and sys.argv[1] == "baselines":
        schemes = BASELINES
        out_file = "bootstrap_baselines.csv"
    else:
        schemes = OPTIONS
        out_file = "bootstrap_alpha.csv"

    # bootstrap every language x scheme
    for language in LANGUAGES:
        for scheme in schemes:
            verses = load_tokens(language, scheme)

            # least squares: alpha on the full corpus + 95% CI
            # same random draws for every combination, so results are reproducible
            #might actually be redundant?
            random.seed(SEED)
            alpha = ls_fit(verses)
            low, high = bootstrap_alpha(verses, ls_fit, n_boot=N_BOOT)

            # MLE: alpha and xmin on the full corpus from Ani's mle_alpha
            r = mle_alpha(language, scheme)
            xmin = r["xmin"]
            mle = r["alpha"]
            # MLE 95% CI, with the same random draws as least squares
            random.seed(SEED)
            mle_low, mle_high = bootstrap_alpha(verses, mle_fit, n_boot=N_BOOT)

            rows.append([language, scheme, alpha, low, high,
                         xmin, mle, mle_low, mle_high])
            print(language, scheme, round(alpha, 3), round(low, 3), round(high, 3),
                  "| mle", round(mle, 3), round(mle_low, 3), round(mle_high, 3),
                  "xmin", xmin)

    # save the results so the table and plots can read them later
    # without rerunning the bootstrap (which is slow)
    with open(CACHE_DIR / out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["language", "scheme", "alpha", "low", "high",
                         "xmin", "mle_alpha", "mle_low", "mle_high"])  # header
        writer.writerows(rows)                                         # one row per combination
    print("saved", out_file)

#why bootstrap?
#we have only one bible per language, so we can't see directly how much alpha would change with another text
#so we imitate other bibles: we draw 7,446 verses at random with replacement, compute alpha and repeat this 1000 times
#then we drop the 25 smallest and the 25 largest alphas, the rest is the 95% interval

#why whole verses and not single words?
#the project pdf asks for bootstrap over verses, and this keeps the words of a verse together

#why do we choose xmin again in every resample?
#because xmin is also an estimate, this way its uncertainty is part of the interval
#i first tried it with a fixed xmin and it was also biased

#which estimate do we trust, least squares or MLE?
#least squares with rmax 500: alpha is inside its own interval in 35/35 cases and the intervals are narrow (0.009-0.018)
#MLE: inside in only 21/35 in my run (20/35 in lexi's run)
#in my run all 14 misses have xmin 7 or less, so there MLE depends on rare words
#and rare words change the most when we resample: if a word occurs once and its verse is drawn twice, it now occurs twice
#when xmin is 18 or more MLE is always inside, but the interval is about ten times wider (around 0.15)
#what we decided: least squares with rmax 500 as the main result, and we also report MLE

#potential problem: this shows that least squares is more stable for our data, not that it gives the true alpha
#potential problem: alpha is always in the upper half of its interval, so there is a small bias

"""
compile log

(intro_cl) lexi@lexi-Yoga-7-14IRL8:~/m1-s1/intro to cl/intro_to_cl_project$ python3 -m src.partA.midway_alignment_test
en {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
fr {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
de {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
fi {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
tr {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
(intro_cl) lexi@lexi-Yoga-7-14IRL8:~/m1-s1/intro to cl/intro_to_cl_project$ python3 -m src.partA.bootstrap
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 259/259 [00:00<00:00, 2017.36it/s]
en ws_raw 1.069 1.059 1.072 | mle 1.22 1.141 1.178 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 258/258 [00:00<00:00, 2288.85it/s]
en ws_lower 1.096 1.086 1.099 | mle 1.22 1.146 1.179 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 266/266 [00:00<00:00, 2969.92it/s]
en spacy 1.094 1.085 1.099 | mle 1.33 1.284 1.397 xmin 9.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 328/328 [00:00<00:00, 3437.64it/s]
en xlmr 1.022 1.014 1.026 | mle 1.008 0.988 1.16 xmin 120.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 328/328 [00:00<00:00, 4320.01it/s]
en bpe2000 0.949 0.942 0.953 | mle 1.077 0.995 1.079 xmin 21.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 276/276 [00:00<00:00, 2987.66it/s]
en bpe8000 1.104 1.095 1.108 | mle 1.362 1.292 1.35 xmin 4.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 276/276 [00:00<00:00, 2965.65it/s]
en bpe32000 1.108 1.1 1.112 | mle 1.178 1.156 1.404 xmin 38.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 239/239 [00:00<00:00, 1673.09it/s]
fr ws_raw 1.029 1.019 1.033 | mle 1.089 1.02 1.097 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 234/234 [00:00<00:00, 1630.73it/s]
fr ws_lower 1.065 1.055 1.069 | mle 1.087 1.013 1.11 xmin 4.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 258/258 [00:00<00:00, 2252.13it/s]
fr spacy 1.047 1.038 1.052 | mle 1.207 1.163 1.213 xmin 5.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 354/354 [00:00<00:00, 3166.67it/s]
fr xlmr 0.96 0.954 0.964 | mle 1.055 0.932 1.086 xmin 45.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 361/361 [00:00<00:00, 4350.39it/s]
fr bpe2000 0.911 0.905 0.914 | mle 0.986 0.918 1.005 xmin 50.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 301/301 [00:00<00:00, 2728.01it/s]
fr bpe8000 1.061 1.053 1.065 | mle 1.157 1.103 1.149 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 287/287 [00:00<00:00, 2391.93it/s]
fr bpe32000 1.09 1.083 1.096 | mle 1.255 1.213 1.254 xmin 5.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 251/251 [00:00<00:00, 2839.09it/s]
de ws_raw 1.016 1.005 1.018 | mle 1.146 1.066 1.096 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 241/241 [00:00<00:00, 2889.48it/s]
de ws_lower 1.034 1.023 1.037 | mle 1.155 1.075 1.104 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 254/254 [00:00<00:00, 3527.74it/s]
de spacy 1.048 1.038 1.051 | mle 1.253 1.151 1.26 xmin 5.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 340/340 [00:00<00:00, 5067.80it/s]
de xlmr 0.939 0.934 0.945 | mle 0.968 0.933 1.01 xmin 78.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 358/358 [00:00<00:00, 7098.94it/s]
de bpe2000 0.873 0.866 0.876 | mle 1.028 0.853 1.044 xmin 26.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 279/279 [00:00<00:00, 4418.04it/s]
de bpe8000 1.06 1.05 1.063 | mle 1.143 1.093 1.127 xmin 5.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 273/273 [00:00<00:00, 4135.30it/s]
de bpe32000 1.077 1.067 1.08 | mle 1.254 1.168 1.248 xmin 5.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 195/195 [00:00<00:00, 2093.81it/s]
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:743: OptimizeWarning: Initial guess is not within the specified bounds
  result = scipy.optimize.minimize(fit_function,
fi ws_raw 0.961 0.945 0.963 | mle 0.916 0.879 0.957 xmin 1.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 194/194 [00:00<00:00, 2117.41it/s]
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:743: OptimizeWarning: Initial guess is not within the specified bounds
  result = scipy.optimize.minimize(fit_function,
fi ws_lower 0.965 0.95 0.968 | mle 0.916 0.881 0.969 xmin 1.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 213/213 [00:00<00:00, 2743.98it/s]
fi spacy 0.959 0.947 0.963 | mle 1.065 0.968 0.997 xmin 2.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 356/356 [00:00<00:00, 5480.07it/s]
fi xlmr 0.813 0.805 0.816 | mle 0.922 0.79 0.943 xmin 57.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 383/383 [00:00<00:00, 7736.97it/s]
fi bpe2000 0.735 0.73 0.739 | mle 0.895 0.564 0.922 xmin 43.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 242/242 [00:00<00:00, 4035.10it/s]
fi bpe8000 0.895 0.884 0.897 | mle 0.851 0.827 0.881 xmin 16.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 220/220 [00:00<00:00, 2740.63it/s]
fi bpe32000 1.017 1.005 1.02 | mle 1.071 0.972 1.0 xmin 2.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 183/183 [00:00<00:00, 1863.18it/s]
tr ws_raw 0.759 0.747 0.763 | mle 0.963 0.849 0.888 xmin 1.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 187/187 [00:00<00:00, 1856.41it/s]
tr ws_lower 0.783 0.771 0.787 | mle 0.978 0.867 0.91 xmin 1.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 197/197 [00:00<00:00, 2005.94it/s]
tr spacy 0.802 0.789 0.805 | mle 0.99 0.904 0.931 xmin 3.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 340/340 [00:00<00:00, 5487.60it/s]
tr xlmr 0.716 0.71 0.719 | mle 0.802 0.644 0.825 xmin 61.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 385/385 [00:00<00:00, 4947.30it/s]
tr bpe2000 0.622 0.617 0.626 | mle 0.562 0.543 0.655 xmin 265.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 236/236 [00:00<00:00, 4036.77it/s]
tr bpe8000 0.735 0.725 0.738 | mle 0.733 0.703 0.763 xmin 38.0
Calculating best minimal value for power law fit
Fitting xmin: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 199/199 [00:00<00:00, 2402.39it/s]
tr bpe32000 0.881 0.869 0.884 | mle 0.989 0.907 0.936 xmin 3.0
saved bootstrap_alpha.csv
"""