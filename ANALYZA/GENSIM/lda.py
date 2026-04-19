import os
import glob
from gensim.models import LdaModel
import json
from gensim.corpora import Dictionary 
from pyLDAvis import gensim_models as gensimvis
import pyLDAvis

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

# 
input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "lda/vystupmulti50")
model_folder = os.path.join(os.path.dirname(__file__), "lda/updatemulti50")
os.makedirs(output_folder, exist_ok=True)

# načtení KČV 
with open(os.path.join(os.path.dirname(__file__),"..", "lemmasstop.json")) as f:
    kcv = json.load(f)
    print(f"Loaded {len(kcv)} documents for common dictionary.")

comm_dictionary = Dictionary(kcv)
comm_dictionary.filter_extremes(no_below=5, no_above=0.5) # odstranění slov, která se vyskytují v méně než 5 dokumentech nebo ve více než 50% dokumentů


# seznam stop slov 
stop = ["být", "mít", "tam", "už", "se", "ten", "co"]

# načtení názvů souborů
with open (os.path.join(os.path.dirname(__file__), "..", "nazvy.json"), encoding="utf-8") as f:
    names = json.load(f)

# načtení předtrénovaného LDA modelu
model = LdaModel.load(os.path.join(model_folder, "ldamodel50_updated.model"))

#top témata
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

    # příprava korpusu pro LDA
    doc_names = list(data.keys())
    bow_corpus = [comm_dictionary.doc2bow(data[k]) for k in doc_names]

    unseen = bow_corpus[0]
    vector = model[unseen]

    # vizualizace pomocí pyLDAvis
    vis = gensimvis.prepare(model, bow_corpus, comm_dictionary)
    output_path = os.path.join(output_folder, f"{filename}_lda.html")
    pyLDAvis.save_html(vis, output_path)

    # funkce pro získání top N témat pro každou báseň
    def top_n_topics_per_doc(ldamodel, bow_corpus, doc_names, topn=5, topwords=10):
        results = []
        for i, bow in enumerate(bow_corpus):
            topics = ldamodel.get_document_topics(bow, minimum_probability=0.0)
            topics = sorted(topics, key=lambda x: x[1], reverse=True)[:topn]
            topic_info = []
            for topic_num, prob in topics:
                words = [w for w, p in ldamodel.show_topic(topic_num, topn=topwords)]
                topic_info.append((int(topic_num), float(prob), ", ".join(words)))
            results.append((doc_names[i], topic_info))
        return results

    doc_topics = top_n_topics_per_doc(model, bow_corpus, doc_names, topn=5, topwords=10)

    # funkce pro získání top N témat pro celý soubor
    def top_topics_per_file(doc_topics, topn=10):
        all_topics = {}
        for doc_name, topics in doc_topics:
            for topic_num, prob, keywords in topics:
                if topic_num not in all_topics:
                    all_topics[topic_num] = {"prob": 0.0, "keywords": keywords, "count": 0}
                all_topics[topic_num]["prob"] += prob
                all_topics[topic_num]["count"] += 1
    
        # průměrná pravděpodobnost pro každé téma
        for topic_num in all_topics:
            all_topics[topic_num]["prob"] /= all_topics[topic_num]["count"]
        
        sorted_topics = sorted(all_topics.items(), key=lambda x: x[1]["prob"], reverse=True)[:topn]
        return sorted_topics
    
    file_top_topics = top_topics_per_file(doc_topics, topn=10)

    for doc_name, topics in doc_topics:
        print(f"Document: {doc_name} (File title: {title_name})")
        for rank, (topic_num, prob, keywords) in enumerate(topics, start=1):
            print(f"  {rank}. Topic {topic_num}: prob={prob:.4f} keywords={keywords}")
        
        print("\n")

    print(f"\n=== File: {filename} ({title_name}) - Top 10 Topics ===")
    for rank, (topic_num, info) in enumerate(file_top_topics, start=1):
        print(f"  {rank}. Topic {topic_num}: avg_prob={info['prob']:.4f} keywords={info['keywords']}")
        
    # uložení výsledků do textového souboru
    output_txt = os.path.join(output_folder, f"{filename}_topics.txt")
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(f"File: {filename} ({title_name})\n")
        f.write("=" * 80 + "\n\n")
        
        for doc_name, topics in doc_topics:
            f.write(f"Document: {doc_name}\n")
            for rank, (topic_num, prob, keywords) in enumerate(topics, start=1):
                f.write(f"  {rank}. Topic {topic_num}: prob={prob:.4f} keywords={keywords}\n")
            f.write("\n")
        
        f.write(f"\n=== File: {title_name} - Top 10 Topics ===\n")
        for rank, (topic_num, info) in enumerate(file_top_topics, start=1):
            f.write(f"  {rank}. Topic {topic_num}: avg_prob={info['prob']:.4f} keywords={info['keywords']}\n")
    
    print(f"\nSaved results to {output_txt}\n")

  # porovnání autorské tvorby
    if filename.startswith("j."):
        jirous.append((doc_topics))
    if filename.startswith("w."):
        wernisch.append((doc_topics))

topk = 20
topics_jirous = {}
topics_wernisch = {}
for doc_list in jirous:
    for doc_name, topics in doc_list:
        for topic_num, prob, keywords in topics:
            if topic_num not in topics_jirous:
                topics_jirous[topic_num] = 0.0
            topics_jirous[topic_num] += prob

for doc_list in wernisch:
    for doc_name, topics in doc_list:
        for topic_num, prob, keywords in topics:
            if topic_num not in topics_wernisch:
                topics_wernisch[topic_num] = 0.0
            topics_wernisch[topic_num] += prob

sorted_jirous = sorted(topics_jirous.items(), key=lambda x: x[1], reverse=True)[:topk]
sorted_wernisch = sorted(topics_wernisch.items(), key=lambda x: x[1], reverse=True)[:topk]

print(f"\nTop {topk} topics for Jirous across all documents:")
for i, (topic_num, prob) in enumerate(sorted_jirous, start=1):
    keywords = ", ".join([w for w, p in model.show_topic(topic_num, topn=10)])
    print(f"  {i}. Topic {topic_num} (total prob={prob:.4f}) keywords={keywords}")

print(f"\nTop {topk} topics for Wernisch across all documents:")
for i, (topic_num, prob) in enumerate(sorted_wernisch, start=1):
    keywords = ", ".join([w for w, p in model.show_topic(topic_num, topn=10)])
    print(f"  {i}. Topic {topic_num} (total prob={prob:.4f}) keywords={keywords}")

# uložení porovnání do textového souboru
out_txt_authors = os.path.join(output_folder, f"author_comparison_top{topk}_topics.txt")
with open(out_txt_authors, "w", encoding="utf-8") as f: 
    f.write(f"Top {topk} topics for Jirous across all documents:\n")
    for i, (topic_num, prob) in enumerate(sorted_jirous, start=1):
        keywords = ", ".join([w for w, p in model.show_topic(topic_num, topn=10)])
        f.write(f"  {i}. Topic {topic_num} (total prob={prob:.4f}) keywords={keywords}\n")
    f.write("\n" + "=" * 40 + "\n\n")
    f.write(f"Top {topk} topics for Wernisch across all documents:\n")
    for i, (topic_num, prob) in enumerate(sorted_wernisch, start=1):
        keywords = ", ".join([w for w, p in model.show_topic(topic_num, topn=10)])
        f.write(f"  {i}. Topic {topic_num} (total prob={prob:.4f}) keywords={keywords}\n")