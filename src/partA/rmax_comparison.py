#rmax = how many of the most frequent words we use when we fit alpha with least squares
#here we compare three choices: all words, top 1000, top 500
#for each one we compute alpha on the real text (dot) and its bootstrap 95% interval (bar)
#if the choice is good, the dot should be inside its own bar
#output: figures/rmax_comparison_{language}.png

import random
from collections import Counter
import matplotlib.pyplot as plt
from src.partA.config import OPTIONS, SEED, FIG_DIR
from src.partA.cache_io import load_tokens
from src.partA.analysis import ls_alpha
from src.partA.bootstrap import bootstrap_alpha

#one language at a time, we changed this by hand and ran it for en, fr, de, fi and tr
LANGUAGE = "en"
N_BOOT = 1000                   
#None = no limit, all words are used
RMAX_VALUES = [None, 1000, 500]


#bootstrap_alpha wants a function that takes only the verses
#but here we also need to change rmax, so make_fit builds a separate fit function for each rmax
def make_fit(rmax):
    """
    Builds a fit function that computes alpha with a given rmax.

    Args:
        rmax: number of top ranks used in the fit (None = all words).

    Returns:
        A function that takes verses and returns alpha, like ls_fit,
        so it can be passed to bootstrap_alpha.
    """
    def fit(verses):
        #put all the verses in one list, count every token and sort the counts from high to low
        #ls_alpha needs sorted counts because the position in the list is the rank
        tokens = [t for verse in verses for t in verse]
        counts = sorted(Counter(tokens).values(), reverse=True)
        return ls_alpha(counts, rmax=rmax)
    return fit


if __name__ == "__main__":
    #one panel per rmax value, side by side
    fig, axes = plt.subplots(1, len(RMAX_VALUES), figsize=(15, 4.5))

    for ax, rmax in zip(axes, RMAX_VALUES):
        fit = make_fit(rmax)
        outside = 0   #how many dots fall outside their own interval

        for x, scheme in enumerate(OPTIONS):
            #same seed for every combination, so the three rmax values are compared on the same random draws
            random.seed(SEED)
            verses = load_tokens(LANGUAGE, scheme)
            #alpha of the real text
            alpha = fit(verses)
            #lower and upper limit from 1000 resampled texts
            low, high = bootstrap_alpha(verses, fit, n_boot=N_BOOT)
            #is the real alpha inside its own interval?
            inside = low <= alpha <= high
            if not inside:
                outside += 1
            print(rmax, scheme, round(alpha, 3), round(low, 3), round(high, 3),
                  "ok" if inside else "OUTSIDE")

            #interval as a light yellow bar, alpha as a purple dot
            ax.vlines(x, low, high, color="#eda100", lw=8, alpha=0.5)
            ax.plot(x, alpha, "o", ms=7, color="#6250d6")

        name = "all words" if rmax is None else f"top {rmax}"
        ax.set_title(f"rmax = {name}: {outside}/{len(OPTIONS)} outside CI")
        ax.set_xticks(range(len(OPTIONS)))
        ax.set_xticklabels(OPTIONS, rotation=45)
        ax.grid(axis="y", color="#e5e5e2")
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Zipf alpha (least squares)")
    fig.suptitle(f"{LANGUAGE}: alpha (purple dot) and bootstrap 95% CI (yellow bar), n_boot={N_BOOT}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"rmax_comparison_{LANGUAGE}.png", dpi=150)
    print("saved")


#why did we need rmax?
#first i used all words and alpha was often outside its own interval, so we could not trust the bootstrap

#why does this happen?
#the end of the plot has thousands of words that occur only 1-3 times (72% of the vocabulary in english ws_raw, 84% in turkish)
#least squares counts every point equally, so all these rare words pull the line
#and they change the most in the bootstrap: if a word occurs once and its verse is drawn twice, it now occurs twice
#if its verse is not drawn, the word disappears
#so the resampled alphas move away from the real one. the project pdf also warns that least squares is dominated by the rare words

#results: how many alphas are outside their own interval (out of 7 tokenizations)
#      all words   top 1000   top 500
#en        4           3          0
#fr        6           5          0
#de        6           3          0
#fi        6           4          0
#tr        7           4          0
#total   29/35       19/35       0/35

#what we decided: rmax = 500, for all languages and tokenizations
#we first chose it with english only, then we tested the other 4 languages and it was the same

#is alpha the same with every rmax? no
#english ws_raw gives 1.194 with all words, 1.099 with top 1000 and 1.069 with top 500
#so we can compare our alphas with each other, but not with an alpha that uses another rmax

#potential problem: we tried only three values, and the interval doesn't include this choice
#so we don't know if for example 300 would also work, we stopped at 500 because it already worked in all 35 cases
#potential problem: inside the interval means that alpha is stable, not that it is the true alpha
#potential problem: the top 500 words are 76% of the text in english ws_raw but only 42% in turkish ws_raw
#so for turkish alpha describes a smaller part of the text

"""
compilation log

output for english

python3 -m src.partA.rmax_comparison
None ws_raw 1.194 1.224 1.237 OUTSIDE
None ws_lower 1.199 1.229 1.242 OUTSIDE
None spacy 1.45 1.441 1.459 ok
None xlmr 1.624 1.579 1.601 OUTSIDE
None bpe2000 1.22 1.202 1.226 ok
None bpe8000 1.397 1.403 1.422 OUTSIDE
None bpe32000 1.447 1.44 1.458 ok
1000 ws_raw 1.099 1.088 1.102 ok
1000 ws_lower 1.126 1.113 1.127 ok
1000 spacy 1.189 1.174 1.189 OUTSIDE
1000 xlmr 1.104 1.095 1.108 ok
1000 bpe2000 0.987 0.979 0.99 ok
1000 bpe8000 1.18 1.166 1.18 OUTSIDE
1000 bpe32000 1.188 1.174 1.188 OUTSIDE
500 ws_raw 1.069 1.059 1.072 ok
500 ws_lower 1.096 1.086 1.099 ok
500 spacy 1.094 1.085 1.099 ok
500 xlmr 1.022 1.014 1.026 ok
500 bpe2000 0.948 0.941 0.952 ok
500 bpe8000 1.104 1.095 1.108 ok
500 bpe32000 1.108 1.1 1.112 ok
saved
"""
