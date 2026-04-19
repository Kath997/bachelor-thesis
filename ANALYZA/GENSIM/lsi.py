import os
import glob
from gensim.models import LsiModel
import json
from gensim.corpora import Dictionary 

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

# 
input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "lsa/vystup50")
model_folder = os.path.join(os.path.dirname(__file__), "lsa/update50")
os.makedirs(output_folder, exist_ok=True)

# načtení KČV
with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    kcv = json.load(f)
    print(f"Loaded {len(kcv)} documents for common dictionary.")

comm_dictionary = Dictionary(kcv)
comm_dictionary.filter_extremes(no_below=5, no_above=0.5) # odstraní slova, která se vyskytují v méně než 5 dokumentech nebo ve více než 50% dokumentů

model = LsiModel.load(os.path.join(model_folder, "lsamodel50_updated.model"))

stop = ["být", "mít", "tam", "už", "se", "ten", "co"]

# načtení názvů souborů
with open (os.path.join(os.path.dirname(__file__), "..", "nazvy.json"), encoding="utf-8") as f:
    names = json.load(f)

jirous = []
wernisch = []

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

    bow_corpus = [comm_dictionary.doc2bow(doc) for doc in data.values()]
    lsa_corpus = model[bow_corpus]

    # top témata pro jednotlivé dokumenty
    doc_topics = {}
    for doc_id, topics in zip(data.keys(), lsa_corpus):
        sorted_topics = sorted(topics, key=lambda x: abs(x[1]), reverse=True)[:5]
        doc_topics[doc_id] = sorted_topics


    # top témata pro celé dílo
    file_topics = {}
    for topics in lsa_corpus:
        for topic_num, weight in topics:
            if topic_num not in file_topics:
                file_topics[topic_num] = 0
            file_topics[topic_num] += abs(weight)
    sorted_file_topics = sorted(file_topics.items(), key=lambda x: x[1], reverse=True)[:10]

    # uložení výsledků do textového souboru
    output_path = os.path.join(output_folder, f"{filename}_lsa_topics.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for doc_id, topics in doc_topics.items():
            f.write(f"Document: {doc_id}\n")
            for topic_num, weight in topics:
                terms = model.show_topic(topic_num, topn=10)
                terms_str = ", ".join([term for term, prob in terms])
                f.write(f"  Topic {topic_num} (weight {weight:.4f}): {terms_str}\n")
            f.write("\n")
        f.write(f"Top topics for file: {filename}\n")
        for topic_num, total_weight in sorted_file_topics:
            terms = model.show_topic(topic_num, topn=10)
            terms_str = ", ".join([term for term, prob in terms])
            f.write(f"Topic {topic_num} (total weight {total_weight:.4f}): {terms_str}\n")

    # top témata pro autorskou tvorbu
    if filename.startswith("j."):
        jirous.append((doc_topics))
    if filename.startswith("w."):
        wernisch.append((doc_topics))

topk = 20
topics_jirous = {}
for doc in jirous:
    for doc_id, topics in doc.items():
        for topic_num, weight in topics:
            if topic_num not in topics_jirous:
                topics_jirous[topic_num] = 0
            topics_jirous[topic_num] += abs(weight)
sorted_jirous = sorted(topics_jirous.items(), key=lambda x: x[1], reverse=True)[:topk]

topics_wernisch = {}
for doc in wernisch:    
    for doc_id, topics in doc.items():
        for topic_num, weight in topics:
            if topic_num not in topics_wernisch:
                topics_wernisch[topic_num] = 0
            topics_wernisch[topic_num] += abs(weight)
sorted_wernisch = sorted(topics_wernisch.items(), key=lambda x: x[1], reverse=True)[:topk]

print(f"\nTop {topk} topics for Jirous across all documents:")
for i, (topic_num, total_weight) in enumerate(sorted_jirous, start=1):
    terms = model.show_topic(topic_num, topn=10)
    terms_str = ", ".join([term for term, prob in terms])
    print(f"  {i}. Topic {topic_num} (total weight={total_weight:.4f}): {terms_str}")

print(f"\nTop {topk} topics for Wernisch across all documents:")
for i, (topic_num, total_weight) in enumerate(sorted_wernisch, start=1):
    terms = model.show_topic(topic_num, topn=10)
    terms_str = ", ".join([term for term, prob in terms])
    print(f"  {i}. Topic {topic_num} (total weight={total_weight:.4f}): {terms_str}")

# uložení výsledků pro autory do textového souboru
out_txt_authors = os.path.join(output_folder, f"author_comparison_top{topk}_topics.txt")
with open(out_txt_authors, "w", encoding="utf-8") as f: 
    f.write(f"Top {topk} topics for Jirous across all documents:\n")    
    for i, (topic_num, total_weight) in enumerate(sorted_jirous, start=1):
        terms = model.show_topic(topic_num, topn=10)
        terms_str = ", ".join([term for term, prob in terms])
        f.write(f"  {i}. Topic {topic_num} (total weight={total_weight:.4f}): {terms_str}\n")
    f.write(f"\nTop {topk} topics for Wernisch across all documents:\n")
    for i, (topic_num, total_weight) in enumerate(sorted_wernisch, start=1):
        terms = model.show_topic(topic_num, topn=10)
        terms_str = ", ".join([term for term, prob in terms])
        f.write(f"  {i}. Topic {topic_num} (total weight={total_weight:.4f}): {terms_str}\n")   
