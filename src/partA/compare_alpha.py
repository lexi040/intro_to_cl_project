"""
Compares how much alpha changes between languages and between tokenizations.

"""

import pandas as pd

# least squares alpha for every language x tokenization 
data = pd.read_csv("cache/bootstrap_alpha.csv")

# turn the long list into a table: one row per language, one column per tokenizer
compare_table = data.pivot(index="language", columns="scheme", values="alpha")
print(compare_table.round(3))

# same tokenizer, different languages
between_lang = compare_table.max() - compare_table.min()
print(between_lang.round(3))
print("mean between languages:", round(between_lang.mean(), 3))

# same language, different tokenizers
between_tok = compare_table.max(axis=1) - compare_table.min(axis=1)
print(between_tok.round(3))
print("mean between tokenizations:", round(between_tok.mean(), 3))

# Turkish has the lowest alpha for every tokenizer, so we repeat the
# comparison without it to see how much of the difference comes from Turkish
no_tr = compare_table.drop("tr")
lang_no_tr = no_tr.max() - no_tr.min()
tok_no_tr = no_tr.max(axis=1) - no_tr.min(axis=1)

print("mean between languages, no Turkish:", round(lang_no_tr.mean(), 3))
print("mean between tokenizations, no Turkish:", round(tok_no_tr.mean(), 3))


"""
compilation log

(intro_cl) lexi@lexi-Yoga-7-14IRL8:~/m1-s1/intro to cl/intro_to_cl_project$ python3 -m src.partA.compare_alpha
scheme    bpe2000  bpe32000  bpe8000  spacy  ws_lower  ws_raw   xlmr
language                                                            
de          0.873     1.077    1.060  1.048     1.034   1.016  0.939
en          0.949     1.108    1.104  1.094     1.096   1.069  1.022
fi          0.735     1.017    0.895  0.959     0.965   0.961  0.813
fr          0.911     1.090    1.061  1.047     1.065   1.029  0.960
tr          0.622     0.881    0.735  0.802     0.783   0.759  0.716
scheme
bpe2000     0.327
bpe32000    0.226
bpe8000     0.369
spacy       0.291
ws_lower    0.313
ws_raw      0.309
xlmr        0.305
dtype: float64
mean between languages: 0.306
language
de    0.204
en    0.159
fi    0.282
fr    0.180
tr    0.260
dtype: float64
mean between tokenizations: 0.217
mean between languages, no Turkish: 0.156
mean between tokenizations, no Turkish: 0.206
"""