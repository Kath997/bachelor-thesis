import os
import glob
from gensim.models import LsiModel
import json
from gensim.corpora import Dictionary  
from multiprocessing import freeze_support

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

output_folder = os.path.join(os.path.dirname(__file__), "lsa/model100")
os.makedirs(output_folder, exist_ok=True)

# loading KČV jako trénovací data pro Lsi model
with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    all_docs = json.load(f)

dictionary = Dictionary(all_docs)

# odstranění extrémů - slov, která se vyskytují v méně než 5 dokumentech nebo ve více než 50% dokumentů
dictionary.filter_extremes(no_below=5, no_above=0.5)  

# příprava korpusu pro Lsi model
korpus = [dictionary.doc2bow(text) for text in all_docs]

if __name__ == '__main__':
    freeze_support()

    template = dictionary[0] 
    id2word = dictionary.id2token

    # trénování Lsi modelu
    model = LsiModel(corpus=korpus, 
                    id2word=id2word,
                    num_topics=100,
                    chunksize=20000, # kolik dokumentů se načte do paměti najednou
                    
                    )

    # uložení modelu
    model.save(os.path.join(output_folder, "lsamodel100.model"))


