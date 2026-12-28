from collections import Counter
import powerlaw
from src.partA.cache_io import load_tokens
from src.partA.config import LANGUAGES, OPTIONS

for language in LANGUAGES:
    for scheme in OPTIONS:
        verses = load_tokens(language, scheme)
        tokens = [t for verse in verses for t in verse]
        counts = list(Counter(tokens).values())
        model = powerlaw.Fit(counts, discrete=True, verbose=False)
        R, p = model.distribution_compare("power_law", "lognormal")
        print(language, scheme, round(R, 2), round(p, 3))
