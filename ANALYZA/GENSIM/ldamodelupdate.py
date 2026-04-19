import os
import glob
from gensim.models import LdaModel
import json
from gensim.corpora import Dictionary 
from multiprocessing import freeze_support

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

# 
input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "lda/update50")
model_folder = os.path.join(os.path.dirname(__file__), "lda/model50")
os.makedirs(output_folder, exist_ok=True)

with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    kcv = json.load(f)
    print(f"Loaded {len(kcv)} documents for common dictionary.")

comm_dictionary = Dictionary(kcv)
comm_dictionary.filter_extremes(no_below=5, no_above=0.5) # odstranění slov, která se vyskytují v méně než 5 dokumentech nebo ve více než 50% dokumentů

# seznam stop slov 
stop = ["být", "mít", "tam", "už", "se", "ten", "co"]

update = []

# načtení lemmatizovaných sbírek a jejich zpracování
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
        update.extend(data.values())
        
if __name__ == '__main__':
    freeze_support()

    # načtení předtrénovaného LDA modelu
    model = LdaModel.load(os.path.join(model_folder, "ldamodel50.model"))

    # převod nových dokumentů na bag-of-words
    update_bow = [comm_dictionary.doc2bow(doc) for doc in update]

    # aktualizace modelu s novými dokumenty
    model.update(update_bow)

    # uložení aktualizovaného modelu
    model.save(os.path.join(output_folder, "ldamodel50_updated.model"))

