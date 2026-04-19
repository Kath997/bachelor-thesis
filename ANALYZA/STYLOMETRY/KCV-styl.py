import glob
import json
import os
from itertools import chain

# načtení tokenů KČV a uložení do seznamu all_docs
files = glob.glob(os.path.join(os.path.dirname(__file__),'..', 'corpusCzechVerse-master/ccv/*.json'))

all_docs = []

# načtení tokenů z KČV a uložení do seznamu all_docs
for i, file in enumerate(files):

    if (i+1) % 10 == 0:
        print(f"Processing file {i+1}/{len(files)}...")

    with open(file, "r") as f:
        data = json.load(f)

    docs = [
        {
            "autor": doc["p_author"]["name"],
            "title": doc["biblio"]["b_title"],
            "bookid": doc["book_id"],
            "book": [word["token"] for b in list(chain.from_iterable(doc["body"])) for word in b["words"]]
        }
        
        for doc in data 
    ]

    all_docs.extend(docs)

doc_dict = {}

# sloučení tokenů pro stejné bookid
for doc in all_docs:
    if doc["bookid"] not in doc_dict.keys():
        doc_dict[doc["bookid"]] = doc
    else:
        doc_dict[doc["bookid"]]["book"].extend(doc["book"])


# uložení výsledků do textového souboru
with open(os.path.join(os.path.dirname(__file__), "token-stylo.json"), "w", encoding="utf-8") as f:
    json.dump(list(doc_dict.values()), f)



