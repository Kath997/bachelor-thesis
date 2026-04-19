import os
import glob
from gensim.models import LsiModel
import json
import matplotlib.pyplot as plt
from gensim.corpora import Dictionary
from multiprocessing import freeze_support
from wordcloud import WordCloud

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

#
input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "lsa/update100")
model_folder = os.path.join(os.path.dirname(__file__), "lsa/model100")
os.makedirs(output_folder, exist_ok=True)

with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    kcv = json.load(f)
    print(f"Loaded {len(kcv)} documents for common dictionary.")

comm_dictionary = Dictionary(kcv)
comm_dictionary.filter_extremes(no_below=5, no_above=0.5) # odstranění slov, která se vyskytují v méně než 5 dokumentech nebo ve více než 50% dokumentů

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

    # načtení předtrénovaného LSA modelu
    model = LsiModel.load(os.path.join(model_folder, "lsamodel100.model"))

    # převod nových dokumentů na bag-of-words
    update_bow = [comm_dictionary.doc2bow(doc) for doc in update]

    # aktualizace modelu s novými dokumenty
    model.add_documents(update_bow)

    # uložení aktualizovaného modelu
    model.save(os.path.join(output_folder, "lsamodel100_updated.model"))

    for t in range(model.num_topics):
        terms = model.show_topic(t, topn=20)
        term_dict = dict(terms)
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(term_dict)

        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'Topic {t}')
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f'lsa_topic_{t}.png'))
        plt.close()

