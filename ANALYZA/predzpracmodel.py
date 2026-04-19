import glob
import json
import os
from itertools import chain

files = glob.glob(os.path.join(os.path.dirname(__file__), 'corpusCzechVerse-master/ccv/*.json'))

all_docs = []

stop = ["být", "mít", "tam", "už", "se", "ten", "co", "již", "jen", "jak", "tak", "už"]

# zpracování každého souboru a extrakce lemmatizovaných slov, která nejsou v seznamu stop slov, a uložení do jednoho JSON souboru
for i, file in enumerate(files):

    if (i+1) % 10 == 0:
        print(f"Processing file {i+1}/{len(files)}...")

    with open(file, "r") as f:
        data = json.load(f)

    docs = [
        [word["lemma"] for b in list(chain.from_iterable(doc["body"])) for word in b["words"] if word["morph"][0] in ("N", "A", "V", "D") and word["lemma"] not in stop]
        for doc in data #Z - interpunkce, R - předložky, J - spojky, X - neurčitelný slovní druh, F - cizí slova, PQ - zájmena tázací co,, PD - zájmena ukazovací, PZ, PL - zájmena neurčité. 
    ]

    all_docs.extend(docs)

with open(os.path.join(os.path.dirname(__file__), "lemmasstop.json"), "w") as f:
    json.dump(all_docs, f)

