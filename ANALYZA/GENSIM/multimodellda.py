import json
import os
from multiprocessing import freeze_support
from gensim.models.ldamulticore import LdaMulticore
from gensim.corpora import Dictionary
from wordcloud import WordCloud
from matplotlib import pyplot as plt

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

output_folder = os.path.join(os.path.dirname(__file__), "lda/multimodel100")
os.makedirs(output_folder, exist_ok=True)   

# loading KČV jako trénovací data pro LDA model
with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    all_docs = json.load(f)

# vytvoření slovníku a korpusu pro LDA
dictionary = Dictionary(all_docs)

# odstranění extrémů - slov, která se vyskytují v méně než 5 dokumentech nebo ve více než 50% dokumentů
dictionary.filter_extremes(no_below=5, no_above=0.5) 

# příprava korpusu pro LDA 
korpus = [dictionary.doc2bow(text) for text in all_docs] # převod dokumentů na bag-of-words reprezentaci
template = dictionary[0]  
id2word = dictionary.id2token

if __name__ == '__main__':
    freeze_support()
    # trénování LDA modelu
    model = LdaMulticore(corpus=korpus,
                    id2word=id2word,
                    num_topics=100, 
                    random_state=42,
                    passes=20, # kolikrát se projde celý korpus
                    iterations=50, # počet iterací pro každý dokument
                    eta='auto',
                    per_word_topics=True,
                    workers=8,
                    eval_every=None,
                    chunksize=10000 # kolik dokumentů se načte do paměti najednou

                    )

    # uložení modelu
    model.save(os.path.join(output_folder, "ldamodel100.model"))
    model = LdaMulticore.load(os.path.join(output_folder, "ldamodel100.model"))

    # vizualizace témat pomocí WordCloud
    for t in range(model.num_topics):
        plt.figure()
        plt.imshow(WordCloud(background_color='white').fit_words(dict(model.show_topic(t))))
        plt.axis("off")
        plt.title(f"Topic #{t}")
        plt.savefig(os.path.join(output_folder, f"model100_topic_{t}.png"))
        plt.close()
