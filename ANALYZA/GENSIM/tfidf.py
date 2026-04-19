import os
import glob
import json
import numpy as np
from gensim.corpora import Dictionary
from gensim.models import TfidfModel

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "tfidf/VYSTUP1")
model_folder = os.path.join(os.path.dirname(__file__), "tfidf/model")
os.makedirs(output_folder, exist_ok=True)

SCORE_DECIMALS = 2

# načtení názvů souborů
with open (os.path.join(os.path.dirname(__file__), "..", "nazvy.json"), encoding="utf-8") as f:
    names = json.load(f)

# seznam stop slov 
stop = ["být", "mít", "tam", "už", "se", "ten", "co", "tak", "jak", "jen", "tu", "jenom", "aspoň", "kde"]

# souhrnné skóre autorů počítané z plných TF-IDF vektorů
keywords_jirous = {}
keywords_wernisch = {}

# načtení natrénovaného TF-IDF modelu
model = TfidfModel.load(os.path.join(model_folder, "tfidfmodel.model"))
dictionary = Dictionary.load(os.path.join(model_folder, "tfidf_dictionary.dict"))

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
        
    filename = os.path.splitext(os.path.basename(filepath))[0] 
    title_name = names.get(filename, filename)

    lemmata_list = list(data.values())
    lemma_corpus = [dictionary.doc2bow(text, allow_update=False) for text in lemmata_list]
    tfidf_weights = [model[doc] for doc in lemma_corpus]

    # výběr top_k klíčových slov pro každý dokument
    top_k = 5
    doc_names = list(data.keys())
    keywords_per_doc = {}

    for doc_name, doc in zip(doc_names, tfidf_weights):
        # seřazení podle TF-IDF skóre a výběr top_k
        doc_sorted = sorted(doc, key=lambda x: x[1], reverse=True)
        top_terms = doc_sorted[:top_k]
        keywords = [dictionary[word_id] for word_id, weight in top_terms]
        keywords_per_doc[doc_name] = [{"term": dictionary[word_id], "score": float(np.round(weight, SCORE_DECIMALS))}
                                      for word_id, weight in top_terms]

        # výpis top_k klíčových slov pro tento dokument
        print(f"\nTop {top_k} TF-IDF keywords for document '{doc_name}' in collection '{title_name}':")
        print([[dictionary[id], f"{freq:.{SCORE_DECIMALS}f}"] for id, freq in top_terms])

    # výpočet souhrnných TF-IDF skóre pro celý soubor
    file_scores = np.zeros(len(dictionary), dtype=float)
    for doc in tfidf_weights:
        for wid, w in doc:
            file_scores[wid] += w

    top_k_file = 10
    file_top_terms = []
    if file_scores.sum() > 0:
        nonzero_idx = np.flatnonzero(file_scores)
        top_k_file = min(top_k_file, len(nonzero_idx))
        top_idx = nonzero_idx[np.argsort(file_scores[nonzero_idx])[-top_k_file:]][::-1]
        file_top_terms = [(dictionary[i], float(np.round(file_scores[i], SCORE_DECIMALS))) for i in top_idx]
    
    # uložení klíčových slov do textového souboru
    out_txt = os.path.join(output_folder, f"{filename}_top{top_k}_keywords.txt")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"File: {filename} ({title_name})\n")
        f.write("=" * 60 + "\n")
        for doc_name, kw in keywords_per_doc.items():
            f.write(f"\nDocument: {doc_name}\n")
            for i, item in enumerate(kw, start=1):
                f.write(f"  {i}. {item['term']} (score={item['score']:.{SCORE_DECIMALS}f})\n")

    # uložení souhrnných klíčových slov pro celý soubor
        f.write("\n" + "-" * 40 + "\n")
        f.write(f"Top {top_k_file} keywords for whole file (sum TF-IDF across documents):\n")
        if file_top_terms:
            for i, (term, score) in enumerate(file_top_terms, start=1):
                f.write(f"  {i}. {term} (score={score:.{SCORE_DECIMALS}f})\n")
        else:
            f.write("  (no terms)\n")

    print(f"\nSaved keywords to: {out_txt}")
    if file_top_terms:
        formatted_file_top_terms = [(term, f"{score:.{SCORE_DECIMALS}f}") for term, score in file_top_terms]
        print(f"Top {top_k_file} file-level keywords: {formatted_file_top_terms}")


    # porovnání autorské tvorby 
    author_scores = None
    if filename.startswith("j."):
        author_scores = keywords_jirous
    elif filename.startswith("w."):
        author_scores = keywords_wernisch

    if author_scores is not None:
        for doc in tfidf_weights:
            for wid, w in doc:
                term = dictionary[wid]
                if term not in author_scores:
                    author_scores[term] = 0.0
                author_scores[term] += float(w)

topk = 20
sorted_jirous = sorted(keywords_jirous.items(), key=lambda x: x[1], reverse=True)[:topk]
sorted_wernisch = sorted(keywords_wernisch.items(), key=lambda x: x[1], reverse=True)[:topk]
print(f"\nTop {topk} keywords for Jirous across all documents:")
for i, (term, score) in enumerate(sorted_jirous, start=1):
    print(f"  {i}. {term} (total score={score:.{SCORE_DECIMALS}f})")
print(f"\nTop {topk} keywords for Wernisch across all documents:")
for i, (term, score) in enumerate(sorted_wernisch, start=1):
    print(f"  {i}. {term} (total score={score:.{SCORE_DECIMALS}f})")

# uložení do txt
out_txt_authors = os.path.join(output_folder, f"author_comparison_top{topk}_keywords.txt")
with open(out_txt_authors, "w", encoding="utf-8") as f: 
    f.write(f"Top {topk} keywords for Jirous across all documents:\n")
    for i, (term, score) in enumerate(sorted_jirous, start=1):
        f.write(f"  {i}. {term} (total score={score:.{SCORE_DECIMALS}f})\n")
    f.write("\n" + "=" * 40 + "\n\n")
    f.write(f"Top {topk} keywords for Wernisch across all documents:\n")
    for i, (term, score) in enumerate(sorted_wernisch, start=1):
        f.write(f"  {i}. {term} (total score={score:.{SCORE_DECIMALS}f})\n")



