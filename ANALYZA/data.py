import os 
import json

input_folder = os.path.join(os.path.dirname(__file__), "data")
output_folder = os.path.join(os.path.dirname(__file__), "slovniky")
os.makedirs(output_folder, exist_ok=True)

# načtení dat z textových souborů, zpracování a uložení do JSON formátu
for filepath in os.listdir(input_folder):
    if not filepath.endswith(".txt"):
        continue

    with open(os.path.join(input_folder, filepath), encoding="utf-8") as f:
        text = f.read().strip() 

        bloky = text.split("\n\n\n") #oddělení básní od sebe díky prázdným řádkům

        basne = [blok.split("\n\n") for blok in bloky] 


    for basen in basne: #pokud má báseň méně než 2 řádky, přeskočíme ji (2 řádky == název + prázdný řádek)
        if len(basen) < 2:
            continue
        if basen[0] in ("---", ""): #pokud je název "---" nebo prázdný, nahradíme ho prvním řádkem básně
            basen[0] = basen[1].splitlines()[0] 

    #ukládání dat do slovníku 
    structured_basne = {
        basen[0]: basen[1:]
        for basen in basne
    }
# uložení strukturovaných dat do JSON souboru
    output_path = os.path.join(output_folder, filepath.replace(".txt", ".json"))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(structured_basne, f, indent=2, ensure_ascii=False)  

