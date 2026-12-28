from src.partA.config import LANGUAGES, OPTIONS
from src.partA.cache_io import load_tokens

try:
    from src.partA.bootstrap import BASELINES
except ImportError:
    BASELINES = (
        [f"bigram_{s}" for s in ("spacy", "xlmr", "bpe2000", "bpe8000", "bpe32000")]
        + [f"random_{s}" for s in OPTIONS]
    )


def check_counts(schemes=None, include_baselines=True):
    schemes = list(OPTIONS) + (list(BASELINES) if include_baselines else [])
    for lang in LANGUAGES:
        counts = {}
        for scheme in schemes:
            try:
                counts[scheme] = len(load_tokens(lang, scheme))
            except FileNotFoundError:
                counts[scheme] = None
        print(lang, counts)
        unique_non_none = {v for v in counts.values() if v is not None}
        if len(unique_non_none) > 1:
            print(f"  [WARN] misaligned verse counts for {lang}: {unique_non_none}")


if __name__ == "__main__":
    check_counts(include_baselines=True)


"""
compilation log

(intro_cl) lexi@lexi-Yoga-7-14IRL8:~/m1-s1/intro to cl/intro_to_cl_project$ python3 -m src.partA.midway_alignment_test
en {'ws_raw': 7957, 'ws_lower': 7957, 'spacy': 7957, 'xlmr': 7957, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7957, 'bigram_xlmr': 7957, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7957, 'random_ws_lower': 7957, 'random_spacy': 7957, 'random_xlmr': 7957, 'random_bpe2000': 7957, 'random_bpe8000': 7957, 'random_bpe32000': 7957}
  [WARN] misaligned verse counts for en: {7957, 7446}
fr {'ws_raw': 7957, 'ws_lower': 7957, 'spacy': 7957, 'xlmr': 7957, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7957, 'bigram_xlmr': 7957, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7957, 'random_ws_lower': 7957, 'random_spacy': 7957, 'random_xlmr': 7957, 'random_bpe2000': 7957, 'random_bpe8000': 7957, 'random_bpe32000': 7957}
  [WARN] misaligned verse counts for fr: {7957, 7446}
de {'ws_raw': 7957, 'ws_lower': 7957, 'spacy': 7957, 'xlmr': 7957, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7957, 'bigram_xlmr': 7957, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7957, 'random_ws_lower': 7957, 'random_spacy': 7957, 'random_xlmr': 7957, 'random_bpe2000': 7957, 'random_bpe8000': 7957, 'random_bpe32000': 7957}
  [WARN] misaligned verse counts for de: {7957, 7446}
fi {'ws_raw': 7941, 'ws_lower': 7941, 'spacy': 7941, 'xlmr': 7941, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7941, 'bigram_xlmr': 7941, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7941, 'random_ws_lower': 7941, 'random_spacy': 7941, 'random_xlmr': 7941, 'random_bpe2000': 7941, 'random_bpe8000': 7941, 'random_bpe32000': 7941}
  [WARN] misaligned verse counts for fi: {7941, 7446}
tr {'ws_raw': 7458, 'ws_lower': 7458, 'spacy': 7458, 'xlmr': 7458, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7458, 'bigram_xlmr': 7458, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7458, 'random_ws_lower': 7458, 'random_spacy': 7458, 'random_xlmr': 7458, 'random_bpe2000': 7458, 'random_bpe8000': 7458, 'random_bpe32000': 7458}
  [WARN] misaligned verse counts for tr: {7458, 7446}

(intro_cl) lexi@lexi-Yoga-7-14IRL8:~/m1-s1/intro to cl/intro_to_cl_project$ python3 -m src.partA.midway_alignment_test
en {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
fr {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
de {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
fi {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}
tr {'ws_raw': 7446, 'ws_lower': 7446, 'spacy': 7446, 'xlmr': 7446, 'bpe2000': 7446, 'bpe8000': 7446, 'bpe32000': 7446, 'bigram_spacy': 7446, 'bigram_xlmr': 7446, 'bigram_bpe2000': 7446, 'bigram_bpe8000': 7446, 'bigram_bpe32000': 7446, 'random_ws_raw': 7446, 'random_ws_lower': 7446, 'random_spacy': 7446, 'random_xlmr': 7446, 'random_bpe2000': 7446, 'random_bpe8000': 7446, 'random_bpe32000': 7446}

"""

