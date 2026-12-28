"""Computes α by least squares, plots rank against frequency, and makes the corpus statistics table"""

from collections import Counter
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from collections import Counter
from src.partA.config import LANGUAGES , OPTIONS, FIG_DIR
from src.partA.cache_io import load_tokens
import numpy as np
from scipy.stats import linregress

def get_word_frequencies(tokens):
    counter = Counter(tokens)
    sorted_frequencies = sorted(counter.items(), key=lambda x: x[1], reverse=True)
    rank_frequency_distribution = []
    for rank, (word, frequency) in enumerate(sorted_frequencies, start=1):
        rank_frequency_distribution.append({
            "rank": rank,
            "token": word,
            "frequency": frequency
        })
    return rank_frequency_distribution

def plot_zipf(rank_frequency_distribution, language, sp = False, size = None):
    #scalable i would like to say should work for both sentencepiece bpe tokenizer w mutiple vocab sizes and roberta and spacy tokenizers
    plt.figure(figsize=(7, 7))
    for scheme_name, tokens in rank_frequency_distribution.items():
        #switched order of check first if the list is empty then check if the first element is a string to avoid IndexError
        if isinstance(tokens, list) and isinstance(tokens[0], str):
            dist = get_word_frequencies(tokens)
        else:
            dist = tokens

        ranks = [item["rank"] for item in dist]
        frequencies = [item["frequency"] for item in dist]

        plt.loglog(ranks, frequencies, marker='.', linestyle='none', alpha=0.7, label=scheme_name)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Rank')
    plt.ylabel('Frequency')
    plt.title(f'Zipf\'s Law for {language}')
    plt.legend()
    plt.grid(True)
    if sp and size is not None:
        filename = FIG_DIR / f"zipf_{language}_bpe{size}.png"
    else:
        filename = FIG_DIR / f"zipf_{language}.png"
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

def a2_counts(verses):
    #test to make sure input is a list f verse tokens 
    assert all(isinstance(v, list) for v in verses), "expected list of verses"

    counts = Counter(t for v in verses for t in v)
    return{
        "verses" : len(verses),
        "tokens" : sum(counts.values()),
        "vocabulary" : len(counts),
        "hapax" : sum(1 for c in counts.values() if c == 1),
    }

def a2_stats():
    rows = []
    for language in LANGUAGES:
        for scheme in OPTIONS:
            try:
                s = a2_counts(load_tokens(language, scheme))
            except FileNotFoundError:
                print(f"File not found for {language} with scheme {scheme}. Skipping.")
                continue
            rows.append({"language": language, "scheme": scheme, **s})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv("cache/a2_stats.csv", index=False)

    return df

def same_size(df):
    for language in LANGUAGES:
        nat = a2_counts(load_tokens(language, "spacy"))
        for b in ("random_spacy", "bigram_spacy"):
            s = a2_counts(load_tokens(language, b))
            assert s["verses"] == nat["verses"] and s["tokens"] == nat["tokens"], (language, b)
    return 

def sorted_counts(tokens):
    #counts of each token sorted by descending freq, returned as a numpy array
    return np.array(sorted(Counter(tokens).values(), reverse=True), dtype=float)

def ls_alpha(counts, rmax=None):
    c = np.asarray(counts, float)
    if rmax is not None:
        c = c[:rmax]
    r = np.arange(1, len(c) + 1)
    res = linregress(np.log(r), np.log(c))
    #return aplha > 0
    return -res.slope

