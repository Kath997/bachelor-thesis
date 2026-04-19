import json 
import os
from gensim.models import LdaModel
from gensim.corpora import Dictionary
from wordcloud import WordCloud
from matplotlib import pyplot as plt

output_folder = os.path.join(os.path.dirname(__file__), "lda/model50")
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

# trénování LDA modelu
model = LdaModel(corpus=korpus, 
                id2word=id2word,
                num_topics=50,
                random_state=42,
                passes=20, # kolikrát se projde celý korpus 
                iterations=50, # počet iterací pro každý dokument   
                alpha='auto',
                eta='auto',
                per_word_topics=True,
                update_every=1,
                eval_every=None,
                chunksize=10000 # kolik dokumentů se načte do paměti najednou

                )

# uložení modelu
model.save(os.path.join(output_folder, "ldamodel50.model"))
model = LdaModel.load(os.path.join(output_folder, "ldamodel50.model"))

# vizualizace témat pomocí WordCloud
for t in range(model.num_topics):
    plt.figure()
    plt.imshow(WordCloud(background_color='white').fit_words(dict(model.show_topic(t))))
    plt.axis("off")
    plt.title(f"Topic #{t}")
    plt.savefig(os.path.join(output_folder, f"model50_topic_{t}.png")) 
    plt.close()
