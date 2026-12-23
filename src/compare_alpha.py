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