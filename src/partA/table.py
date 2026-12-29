"""
Corpus statistics and alpha with bootstrap CI for every language and
tokenization, and for the baselines (bigram and random typing).

Run from the project root (after both bootstrap runs): python3 -m src.partA.table
"""

import pandas as pd
from src.partA.config import LANGUAGES, OPTIONS, CACHE_DIR
from src.partA.cache_io import load_tokens
from src.partA.analysis import a2_counts
from src.partA.bootstrap import BASELINES

if __name__ == "__main__":
    # corpus statistics (N, V, hapax) for every language x scheme
    stats = []
    for language in LANGUAGES:
        for scheme in OPTIONS + BASELINES:
            counts = a2_counts(load_tokens(language, scheme))
            stats.append({
                "language": language,
                "scheme": scheme,
                "N": counts["tokens"],
                "V": counts["vocabulary"],
                "hapax": counts["hapax"],
            })
    stats = pd.DataFrame(stats)
    # alpha and its bootstrap CI, saved by bootstrap.py
    # (real texts and baselines are in two files, put them one under the other)
    boot = pd.concat([pd.read_csv(CACHE_DIR / "bootstrap_alpha.csv"),
                      pd.read_csv(CACHE_DIR / "bootstrap_baselines.csv")])
    # join the two tables on language + scheme
    table = stats.merge(boot, on=["language", "scheme"])
    # share of the vocabulary that appears only once
    table["hapax_ratio"] = table["hapax"] / table["V"]
    table = table.round(3)
    table.to_csv(CACHE_DIR / "a3_table.csv", index=False)
    print(table.to_string(index=False))


#what the columns mean:
#N = number of tokens, V = number of different types, hapax = types that occur only once, hapax_ratio = hapax / V
#alpha, low, high = least squares alpha with rmax 500 and its 95% interval
#xmin, mle_alpha, mle_low, mle_high = the same for MLE

#why do we compare on the same verses? all these numbers depend on the size of the text
#so every language has the same 7,446 verses, and we also report N

#what did we find?
#with ws_raw 64% of the finnish types and 62% of the turkish types occur only once, in english 47%
#because every form with a suffix is a new type
#bpe2000 has almost no hapax (2% or less). this is normal: there are only about 2000 pieces, so each one occurs many times
#random typing (ws_raw) has a huge vocabulary: 92,168 types in english and 93% are hapax, the real text has 12,054 and 47%
#but its alpha is close to 1 in every language (1.01-1.07)
#which to me means a zipf-like curve alone doesn't prove that a text is language

#potential problem: random typing with bpe2000 gives alpha 1.5-1.8
#i would not interpret it, because bpe was trained on the real text and not on random letters
