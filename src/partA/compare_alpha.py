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

#question: does alpha change more between languages or between tokenizations?
#between languages: 0.305 on average (highest - lowest language, for the same tokenizer)
#between tokenizations: 0.217 on average (highest - lowest tokenizer, for the same language)
#so it changes more between languages, but a large part of this comes from turkish
#without turkish it is 0.156 and 0.207, which to me means the two effects are about the same size
#these are the numbers from my run, in the log below lexi's run gives almost the same (0.306 and 0.217, 0.156 and 0.206)

#english is always the highest, finnish the second lowest and turkish the lowest
#french and german are close and sometimes switch places

#for which language does the tokenizer matter most?
#finnish (0.28) and turkish (0.26) the most, english (0.16) the least
#in finnish and turkish one word can have many suffixes, so every form is a separate type (ev, evde, evlerimizden)
#subword tokenizers cut these forms into shared pieces, so the tokenizer seems to matter more for these languages

#potential problem: highest - lowest uses only the two extreme values, so one language like turkish can change it a lot
#potential problem: we have only 5 languages, so we can't generalise too much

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