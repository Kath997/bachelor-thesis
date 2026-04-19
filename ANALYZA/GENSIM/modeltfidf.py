import json
from itertools import chain
import os
import glob
from gensim.models import TfidfModel
from gensim.corpora import Dictionary


import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "tfidf/model")
os.makedirs(output_folder, exist_ok=True)

# seznam stop slov 
stop = ["být", "mít", "tam", "už", "se", "ten", "co"]

# loading KČV jako trénovací data pro TF-IDF model
with open(os.path.join(os.path.dirname(__file__), "..", "lemmasstop.json")) as f:
    all_docs = json.load(f)

seznam = []

# načtení sbírek pro rozšíření korpusu
for filepath in glob.glob(os.path.join(input_folder, "*.json")):
    
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
      
        for key, values in data.items():
            # ["slovo", "lemma", "XPOS"]
            lemmata = []
            for row in values: 
                if isinstance(row, (list, tuple)) and len(row) > 1 and row[2].startswith(("N", "A", "V", "D")) and row[1] not in stop:
                    lemmata.append(row[1])  # Noun, Adjective, Verb, D - Adverb, C - numeral, P - pronoun, T - particle
            data[key] = lemmata

        seznam.extend(data.values())

# přidání nových dokumentů do trénovacího korpusu
all_docs.extend(seznam)
print(f"Total documents for training: {len(all_docs)}")

# vytvoření slovníku a korpusu pro TF-IDF model
dictionary = Dictionary(all_docs)

korpus = [dictionary.doc2bow(text) for text in all_docs] # converting list of documents (corpus) into vectorized form

model = TfidfModel(corpus=korpus, 
                   id2word=dictionary, 
                   normalize=True)

# uložení modelu
model.save(os.path.join(output_folder, "tfidfmodel.model"))
dictionary.save(os.path.join(output_folder, "tfidf_dictionary.dict"))
model = TfidfModel.load(os.path.join(output_folder, "tfidfmodel.model"))

