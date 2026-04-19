import os
import glob
from gensim.models import KeyedVectors
import json
from itertools import chain
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.cm as cm
from sklearn.preprocessing import normalize

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
model_folder = os.path.join(os.path.dirname(__file__), "word2vec/model")

output_folder = os.path.join(os.path.dirname(__file__), "word2vec/tests/vystup.cbow.SYNV9") 
#output_folder = os.path.join(os.path.dirname(__file__), "word2vec/vystup.sg.SYNV9")
#output_folder = os.path.join(os.path.dirname(__file__), "word2vec/vystup.sg.KCV")
#output_folder = os.path.join(os.path.dirname(__file__), "word2vec/vystup.cbow.KCV")
os.makedirs(output_folder, exist_ok=True)

with open (os.path.join(os.path.dirname(__file__), "..", "nazvy.json"), encoding="utf-8") as f:
    names = json.load(f)

all_clusters = {}

jirous = []
wernisch = []

model = KeyedVectors.load_word2vec_format(os.path.join(model_folder, "lemmas.cbow-vectors-d500-w5-ns5.txt"), binary=False)
#model = KeyedVectors.load_word2vec_format(os.path.join(model_folder, "lemmas.sg-vectors-d500-w5-ns5.txt"), binary=False)
#model = KeyedVectors.load(os.path.join(model_folder, "word2vecKCV.sg.d500.kv"))
#model = KeyedVectors.load(os.path.join(model_folder, "word2vecKCV.cbow.d500.kv"))

# K-means pro jednotlivé soubory
kmeans = KMeans(n_clusters=5,       # počet clusterů
                init='k-means++',   #metoda pro inicializaci centroidů
                n_init="auto",          #kolikrát spustit algoritmus s různými centroidy
                max_iter=2000,       #max počet iterací pro jedno spuštění
                tol=1e-4,            
                copy_x=True,        
                algorithm='lloyd',
                random_state=42)   #pro replikovatelnost výsledků

# načtení dat a zpracování pro každý soubor
for filepath in glob.glob(os.path.join(input_folder, "*.json")):
    
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
        lemmata = []
        lemma = [subsublist[1] for sublist in data.values() for subsublist in sublist if subsublist[2].startswith(('N', 'A', 'V', 'D'))] #analýza pro Nouns, Adjectives, Verbs 
        lemmata.append(lemma)
        lemmata = list(chain.from_iterable(lemmata))
        
    filename = os.path.splitext(os.path.basename(filepath))[0]
    title_name = names[filename]

    if filename.startswith("j."):
        jirous.append(lemmata)

    if filename.startswith("w."):
        wernisch.append(lemmata)

    vectors = {lemma: model[lemma] for lemma in lemmata if lemma in model}

    X = np.array(list(vectors.values()))
    words = list(vectors.keys())

    X = normalize(X)
    
    kmeans.fit(X) #trénink modelu
    centers = kmeans.cluster_centers_

    # 10 nejbližších slov ke každému centeru pomocí cosine similarity
    closest_words = []
    for center in centers:
        sims = cosine_similarity(X, center.reshape(1, -1)).flatten()
        idxs = np.argsort(sims)[-10:][::-1]  # top 10 podobností
        closest_words.append([words[i] for i in idxs])

    all_clusters[title_name] = closest_words

    print(f"\n\nNejbližší slova ke cluster centrům pro {title_name}:")
    for i, words in enumerate(closest_words):
        print(f"Cluster {i+1}: {', '.join(words)}")


# uložení všech clusterů do textového souboru
with open(os.path.join(output_folder, 'all_clusters.txt'), 'w', encoding='utf-8') as f_out:
    for title_name, clusters in all_clusters.items():
        f_out.write(f'\n{"="*60}\n')
        f_out.write(f'File: {title_name}\n')
        f_out.write(f'{"="*60}\n\n')
        for i, words in enumerate(clusters):
            f_out.write(f'Cluster {i}:\n')
            f_out.write(', '.join(words) + '\n\n')

print(f"Saved all clusters")

# K-means pro autorskou tvorbu Jirouse a Wernische
kmeans = KMeans(n_clusters=10,       # počet clusterů
                init='k-means++',   #metoda pro inicializaci centroidů
                n_init="auto",          #kolikrát spustit algoritmus s různými centroidy
                max_iter=2000,       #max počet iterací pro jedno spuštění
                tol=1e-4,              #přesnost
                copy_x=True,        
                algorithm='lloyd',
                random_state=42) 

vectors = {lemma: model[lemma] for lemma in chain.from_iterable(jirous) if lemma in model}
X = np.array(list(vectors.values()))
words = list(vectors.keys())   
kmeans.fit(X) #trénink modelu
centers = kmeans.cluster_centers_

# 10 nejbližších slov ke každému centeru pomocí cosine similarity
closest_words = []
for center in centers:
    sims = cosine_similarity(X, center.reshape(1, -1)).flatten()
    idxs = np.argsort(sims)[-10:][::-1]  
    closest_words.append([words[i] for i in idxs])

print(f"Nejbližší slova ke cluster centrům pro Jirouse:")
for i, words in enumerate(closest_words):
    print(f"Cluster {i+1}: {', '.join(words)}")

# uložení clusterů pro Jirouse do textového souboru
with open(os.path.join(output_folder, 'jirous.txt'), 'w', encoding='utf-8') as f_out:
    f_out.write(f'\n{"="*60}\n')
    f_out.write(f'Clusters\n')
    f_out.write(f'{"="*60}\n\n')
    for i, words in enumerate(closest_words):
        f_out.write(f'Cluster {i}:\n')
        f_out.write(', '.join(words) + '\n\n')


vectors = {lemma: model[lemma] for lemma in chain.from_iterable(wernisch) if lemma in model}
X = np.array(list(vectors.values()))
words = list(vectors.keys())   
kmeans.fit(X) #trénink modelu
centers = kmeans.cluster_centers_

# 10 nejbližších slov ke každému centeru pomocí cosine similarity
closest_words = []
for center in centers:
    sims = cosine_similarity(X, center.reshape(1, -1)).flatten()
    idxs = np.argsort(sims)[-10:][::-1] 
    closest_words.append([words[i] for i in idxs])
print(f"Nejbližší slova ke cluster centrům pro Wernische:")
for i, words in enumerate(closest_words):
    print(f"Cluster {i+1}: {', '.join(words)}")

# uložení clusterů pro Wernische do textového souboru
with open(os.path.join(output_folder, 'wernisch.txt'), 'w', encoding='utf-8') as f_out:
    f_out.write(f'\n{"="*60}\n')
    f_out.write(f'Clusters\n')
    f_out.write(f'{"="*60}\n\n')
    for i, words in enumerate(closest_words):
        f_out.write(f'Cluster {i}:\n')
        f_out.write(', '.join(words) + '\n\n')
