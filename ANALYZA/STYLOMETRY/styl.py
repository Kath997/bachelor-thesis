from faststylometry import Corpus
from faststylometry import calculate_burrows_delta
from sklearn.decomposition import PCA
import os
import glob
import json

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "vystup")
os.makedirs(output_folder, exist_ok=True)

# načtení KČV jako trénovací data 
with open(os.path.join(os.path.dirname(__file__), "token-stylo.json")) as f:
    all_docs = json.load(f)

with open (os.path.join(os.path.dirname(__file__), "..", "nazvy.json"), encoding="utf-8") as f:
    names = json.load(f)

############################################################################

# uložení sbírek do korpusu
autors = []
books = []
tokens = []

# načtení sbírek
for filepath in glob.glob(os.path.join(input_folder, "*.json")):
    
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
      
        for key, values in data.items():
            # ["slovo", "lemma", "XPOS"]
            tokeny = []
            for row in values: 
                if isinstance(row, (list, tuple)) and len(row) > 1:
                    tokeny.append(row[0]) 
            data[key] = tokeny

    tokens.append(tokeny)

    filename = os.path.splitext(os.path.basename(filepath))[0] 
    title_name = names.get(filename, filename)

    books.append(title_name)

    if filename.startswith("j."):
        autor = "Ivan Martin Jirous"
        autors.append(autor)

    elif filename.startswith("w."):
        autor = "Ivan Wernisch"
        autors.append(autor)

# vytvoření korpusu pro sbírky
korpus_poems = Corpus(autors, books, tokens)

####################################################################################################

# uložení KČV do korpusu
authors_kcv = [doc["autor"] for doc in all_docs]
books_kcv = [doc["title"] for doc in all_docs]
tokens_kcv = [doc["book"] for doc in all_docs]


# přidání sbírek do korpusu KČV
authors_kcv.extend(autors)
books_kcv.extend(books)
tokens_kcv.extend(tokens)

# vytvoření korpusu pro KČV
korpus_kcv = Corpus(authors_kcv, books_kcv, tokens_kcv)

####################################################################################################

# výpočet Burrows Delta
styl = calculate_burrows_delta(korpus_kcv, korpus_poems, vocab_size=1000)

# transponování pro získání vzdáleností z pohledu našich knih
styl = styl.T

author_distances = {}

for i in range(len(styl.index)):
    poem_book = styl.index[i]
    distances = styl.iloc[i].sort_values()
    
    # top 10 nejbližších autorů
    top_authors = list(distances.head(10).items())
    author_distances[poem_book] = top_authors

# zobrazení výsledků
print("\nTop 10 nejbližších autorů z KČV:")
for book, author_list in author_distances.items():
    print(f"\n{book}:")
    for author, avg_distance in author_list:
        print(f"  {author}: {avg_distance:.4f}")

# uložení výsledků do textového souboru
save_path = os.path.join(output_folder, "stylometry_top10_authors1.txt")
with open(save_path, "w", encoding="utf-8") as f:
    f.write("=" * 80 + "\n")
    f.write("TOP 10 NEJBLIŽŠÍCH AUTORŮ Z KČV\n")
    f.write("=" * 80 + "\n\n")
    
    for book, author_list in author_distances.items():
        f.write(f"{book}:\n")
        for i, (author, avg_distance) in enumerate(author_list, 1):
            f.write(f"  {i}. {author}: {avg_distance:.4f}\n")
        f.write("\n")
