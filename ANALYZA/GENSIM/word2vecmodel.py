import json
from itertools import chain
import os
import glob
from gensim.models import word2vec
from gensim.corpora import Dictionary
from gensim import corpora

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "word2vec/model")
os.makedirs(output_folder, exist_ok=True)

# loading KČV jako trénovací data pro model
with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    all_docs = json.load(f)

model = word2vec.Word2Vec(sentences=all_docs,
                          vector_size=500, # dimenzionalita vektorů
                          min_count=5,   # minimální počet výskytů slova v trénovacích datech, aby bylo zahrnuto do modelu
                          workers=4,      # číslo workerů pro trénování modelu (více workerů může urychlit trénování na vícejádrových procesorech)
                          sg=0)           # 1 = skip-gram; 0 = CBOW

model.save(os.path.join(output_folder, "word2vecKCV.cbow.d500.model"))

# Uložení vektorů ve formátu KeyedVectors pro snadné načítání
model.wv.save(os.path.join(output_folder, "word2vecKCV.cbow.d500.kv"))

print("hotovo")