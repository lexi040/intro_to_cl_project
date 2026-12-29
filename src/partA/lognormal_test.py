from collections import Counter
import csv
import powerlaw
from src.partA.cache_io import load_tokens
from src.partA.config import LANGUAGES, OPTIONS, CACHE_DIR

output_dir = CACHE_DIR / "lognormal_test.csv"
output_dir.parent.mkdir(parents=True, exist_ok=True)

with output_dir.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["language", "scheme", "xmin", "R", "p"])
    for language in LANGUAGES:
        for scheme in OPTIONS:
            verses = load_tokens(language, scheme)
            tokens = [t for verse in verses for t in verse]
            #1d list of token frequencies per unique token
            #which means that the values to be fitted are not conitnuous, they are integeres => discrete
            counts = list(Counter(tokens).values())
            #fits the powerlaw and estimates xmin
            #discrete=true means fitting the vals using discrete pmfs norvalized over x >= xmin (tail slicing)
            model = powerlaw.Fit(counts, discrete=True, verbose=False)
            #negative R favours lognormal, positive R favours power law
            #p is the statistic significance of the test
            R, p = model.distribution_compare("power_law", "lognormal")
            writer.writerow([language, scheme, model.xmin, round(R, 2), round(p, 3)])


#potential probelm from first run fr and fi warnings no valid fits found for distribution 
#could be because of xmin being too high and not enough data points in the tail to fit the distribution
#shock xmin is a problem results are now saved in a csv 
#xmin does what exactly in order to cause this problem 
#xmin is the lowerbound cutoff on token frequencies above which powerlaw treats the distribution as a powerlaw and below which it is ignored for the purpose of fitting the distribution
#xmin in this case means that only tokens that have appeared at least xmin times are considered for fitting the distribution
#apparently powerlaw.Fit automatically estimates xmin by trying different values and selecting the one that minimizes the Kolmogorov-Smirnov distance between the empirical CDF and the fitted power law distribution
#which to me means we just have to work with the xmin powerlaw.Fit returns and draw conclusions from there 

"""
compilation log

(intro_cl) lexi@lexi-Yoga-7-14IRL8:~/m1-s1/intro to cl/intro_to_cl_project$ python3 -m src.partA.lognormal_test
en ws_raw -3.37 0.129
en ws_lower -2.28 0.22
en spacy -6.2 0.029
en xlmr -0.83 0.395
en bpe2000 -3.45 0.134
en bpe8000 -6.76 0.027
en bpe32000 -1.78 0.229
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:776: UserWarning: No valid fits found for distribution lognormal.
  warnings.warn(f"No valid fits found for distribution {self.name}.")
fr ws_raw -0.34 0.345
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:776: UserWarning: No valid fits found for distribution lognormal.
  warnings.warn(f"No valid fits found for distribution {self.name}.")
fr ws_lower -0.17 0.313
fr spacy -1.53 0.256
fr xlmr -2.5 0.179
fr bpe2000 -1.87 0.246
fr bpe8000 0.26 0.724
fr bpe32000 -1.21 0.316
de ws_raw -3.2 0.132
de ws_lower -3.37 0.135
de spacy -5.24 0.049
de xlmr -0.72 0.433
de bpe2000 -4.83 0.068
de bpe8000 -0.88 0.426
de bpe32000 -4.05 0.089
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:743: OptimizeWarning: Initial guess is not within the specified bounds
  result = scipy.optimize.minimize(fit_function,
fi ws_raw 14.23 0.018
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:743: OptimizeWarning: Initial guess is not within the specified bounds
  result = scipy.optimize.minimize(fit_function,
fi ws_lower 16.25 0.006
fi spacy -3.88 0.143
fi xlmr -4.67 0.087
fi bpe2000 -6.42 0.044
/home/lexi/miniforge3/envs/intro_cl/lib/python3.11/site-packages/powerlaw/distributions.py:776: UserWarning: No valid fits found for distribution lognormal.
  warnings.warn(f"No valid fits found for distribution {self.name}.")
fi bpe8000 0.01 0.797
fi bpe32000 -3.32 0.247
tr ws_raw -1.97 0.72
tr ws_lower -0.94 0.858
tr spacy -7.29 0.023
tr xlmr -3.49 0.188
tr bpe2000 -0.01 0.959
tr bpe8000 -0.08 0.857
tr bpe32000 -4.23 0.119

"""