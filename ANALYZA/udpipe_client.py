from urllib.parse import urljoin
import requests
from conllu import parse
import os
import json

# nastavení cest a parametrů pro UDPipe API
UDPIPE_SERVER = "https://lindat.mff.cuni.cz/services/udpipe/api/" 
UDPIPE_MODEL = "czech-pdt-ud-2.15-241121" 

input_folder = os.path.join(os.path.dirname(__file__), "slovniky")
output_folder = os.path.join(os.path.dirname(__file__), "lemma")
os.makedirs(output_folder, exist_ok=True)

# funkce pro zpracování textu pomocí UDPipe API
def process(poem: str) -> str:
    url = urljoin(UDPIPE_SERVER, "process")
    result = requests.get(url,
        {
            "model": UDPIPE_MODEL,
            "data": poem,
            "input": "generic_tokenizer",
            "tagger": True,
            "output": "conllu",
        }
    )
    #print(result.text)
    return result.json()["result"]



# zpracování každé básně a uložení výsledků do nových JSON souborů
for filepath in os.listdir(input_folder):
    if not filepath.endswith(".json"):
        continue
    with open(os.path.join(input_folder, filepath), encoding="utf-8") as f:
        data = json.load(f)
        data = {k: " ".join(v) for k, v in data.items()}
        #print(data.values())

    result = {}
    for title, raw_text in data.items():
        processed = process(raw_text)
        lemma_xpos = [
            [token["form"], token["lemma"], token["xpos"]]
            for sentence in parse(processed)
            for token in sentence
        ]
        result[title] = lemma_xpos



    # uložení zpracovaných dat do nových JSON souborů
    output_path = os.path.join(output_folder, filepath.replace(".json", "_lemmatized.json"))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)


