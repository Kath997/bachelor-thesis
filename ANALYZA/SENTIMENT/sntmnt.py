import os
import glob
import json
from transformers import pipeline
import torch
from prettytable import PrettyTable
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

input_folder = os.path.join(os.path.dirname(__file__), "..", "lemma")
output_folder = os.path.join(os.path.dirname(__file__), "vystup")
os.makedirs(output_folder, exist_ok=True)


with open (os.path.join(os.path.dirname(__file__), "..", "nazvy.json"), encoding="utf-8") as f:
    names = json.load(f)

texts = {}

# načtení textů 
for filepath in glob.glob(os.path.join(input_folder, "*.json")):
    
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
      
        chapters = {}
        for key, values in data.items():
            # ["slovo", "lemma", "XPOS"]
            lemmata = []
            for row in values: 
                if isinstance(row, (list, tuple)) and len(row) > 1:
                    lemmata.append(row[0]) 
            chapters[key] = lemmata
        
    filename = os.path.splitext(os.path.basename(filepath))[0] 
    title_name = names.get(filename, filename)

    texts[title_name] = (chapters, filename)


model_id = os.path.join(os.path.dirname(__file__), "FERNET-C5-CSFD-finetuned")
tokenizer_obj = AutoTokenizer.from_pretrained(model_id)
model_obj = AutoModelForSequenceClassification.from_pretrained(model_id)
id2label: dict = model_obj.config.id2label
model_obj.eval()

for book_title, (chapters, filename) in texts.items():
    results_text = [f"{book_title}\n{'='*len(book_title)}\n"]
    # vytvoření tabulky pro výsledky
    table = PrettyTable()
    table.field_names = ["Poem", "Negative", "Positive"]
    table.align["Poem"] = "l"
    table.align["Negative"] = "r"
    table.align["Positive"] = "r"
    
    book_neg_scores = []
    book_pos_scores = []
    
    for chapter_name, lemmata in chapters.items():
        text = " ".join(lemmata)
        inputs = tokenizer_obj(text[:512], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model_obj(**inputs)
        logits = outputs.logits
        probs = softmax(logits.detach().numpy(), axis=-1)
        result = [{"label": id2label[i], "score": float(probs[0][i])} for i in range(len(id2label))]
        
        # mapování na negativní a pozitivní
        label_map = {"LABEL_0": "negative", "LABEL_1": "positive", "0": "negative", "1": "positive"}
        sentiments = {label_map.get(item['label'], item['label']): item['score']*100 for item in result}
        
        # přidání výsledků do textu a tabulky
        neg_score = sentiments.get("negative", 0)
        pos_score = sentiments.get("positive", 0)
        line = f"{chapter_name}: negative {neg_score:.2f}%, positive {pos_score:.2f}%"
        results_text.append(line + "\n")
        table.add_row([chapter_name, f"{neg_score:.2f}%", f"{pos_score:.2f}%"])
        
        # uložení skóre pro výpočet průměru na úrovni knihy
        book_neg_scores.append(neg_score)
        book_pos_scores.append(pos_score)
        
        print(f"{book_title} - {chapter_name}: {result}")
    
    # výpočet průměrného skóre pro celou knihu
    avg_neg_score = sum(book_neg_scores) / len(book_neg_scores) if book_neg_scores else 0
    avg_pos_score = sum(book_pos_scores) / len(book_pos_scores) if book_pos_scores else 0
    
    # přidání celkového skóre do výsledků a tabulky
    results_text.append(f"\n{'='*50}\n")
    results_text.append(f"OVERALL BOOK SCORE:\n")
    results_text.append(f"Average Negative: {avg_neg_score:.2f}%\n")
    results_text.append(f"Average Positive: {avg_pos_score:.2f}%\n")
    
    table.add_row(["─" * 30, "─" * 10, "─" * 10])
    table.add_row(["OVERALL BOOK SCORE", f"{avg_neg_score:.2f}%", f"{avg_pos_score:.2f}%"])

    txt_fname = filename.replace("_lemmatized", "_sentiment") + ".txt"
    prettytable_fname = filename.replace("_lemmatized", "_sentiment_pretty_table") + ".txt"

    # uložení výsledků do textového souboru
    output_path = os.path.join(output_folder, txt_fname)
    with open(output_path, "w", encoding="utf-8") as out_f:
        out_f.writelines(results_text)
    
    logging.info(f"Saved results for {book_title} to {output_path}")

    # uložení tabulky do textového souboru
    output_path = os.path.join(output_folder, prettytable_fname)
    with open(output_path, "w", encoding="utf-8") as out_f:
        out_f.write(f"{book_title}\n")
        out_f.write(str(table))
