"""Enumerate all binary 4-model score tables on three items."""
from itertools import product
from replay import probe
from collections import Counter
c=Counter()
for bits in product(range(2),repeat=12):
 rows=[bits[i:i+3] for i in range(0,12,3)]
 a=probe(rows)
 c['tables']+=1
 c['with_saving']+=a['triangle']<a['baseline']
 c['with_regression']+=a['triangle']>a['baseline']
print(dict(c))
