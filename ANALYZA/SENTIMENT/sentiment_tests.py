import os
import glob
import json
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from prettytable import PrettyTable

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

output_folder = os.path.join(os.path.dirname(__file__), "tests_output")
os.makedirs(output_folder, exist_ok=True)

#testovací texty pro ověření funkčnosti modelu

trytext = "Toto je skvělý den. Jsem velmi šťastný a nadšený z výsledků naší práce!"

trytext2 = """ Jel krajem divný kníže, a chrpy povadly
když z prstů koval mříže a z paží zábradlí
on z vlasů pletl dráty, měl kasematy z dlaní
a hadry za brokáty, zlá slova místo zbraní
on z vlasů pletl dráty, měl kasematy z dlaní
a hadry za brokáty, zlá slova místo zbraní.

Kam šlápl, vyrůstaly jen ocúny a blín
když slzy nezůstaly, tak pomohl jim plyn
hnal vítr plevy z polí a Kristus křičel z kříže
když rány léčil solí ten prapodivný kníže
hnal vítr plevy z polí a Kristus křičel z kříže
když rány léčil solí ten prapodivný kníže.

On pánem byl i sluhou, a svazek ortelů
si svázal černou stuhou, již smáčel v chanelu
a hluchá píseň slábla, když havran značil cestu
již pro potěchu ďábla vyhlásil v manifestu
a hluchá píseň slábla, když havran značil cestu
již pro potěchu ďábla vyhlásil v manifestu.

Měl místo básní spisy a jako prózu mor
a potkany a krysy a difosgen a chlor
měl klobouk z peří rajky a s důstojností snoba
on vymýšlel si bajky, v nichž vítězila zloba
měl klobouk z peří rajky a s důstojností snoba
on vymýšlel si bajky, v nichž vítězila zloba.

Měl pendrek místo práva a statky pro gardu
v níž vrazi řvali sláva pro rudou kokardu
on lidem spílal zrádců, psal hesla do podloubí,
v nichž podle vkusu vládců lež s neřestí se snoubí
on lidem spílal zrádců, psal hesla do podloubí
v nichž podle vkusu vládců lež s neřestí se snoubí.

Dál kníže nosí věnce tou zemí zděšenou
on strach má za spojence, jde s hlavou svěšenou
a netuší, že děti z té země, v které mrazí
prostě a bez závěti mu jednou hlavu srazí
a netuší, že děti z té země, v které mrazí
prostě a bez závěti mu jednou hlavu srazí.
"""
# KRYL, Karel. Divný kníže - text. KaraokeTexty.cz [online]. [cit. 2026-03-03]. Dostupné z: https://www.karaoketexty.cz/texty-pisni/kryl-karel/divny-knize-8298

trytext3 = """Chodim po tom městě
nemám ani na tramvaj
neni jaksi na místě
že bych se z toho vyhrabal

Pučil sem si pětistovku
a od výčepu k báru
sem ji mezi prstama
proměnil v mlžnou páru

Hej hej sem mladej
připadá mi to děsný
ale začíná mi bejt
tohle město těsný

Ani šanci nemám
že se ráno nasnídám
příteli se ozvu
na oběd se pozvu

Z hlediska věčnosti
sem plnej blbostí
sub speciae aeternitatis
holky holky Dakkar Paris

Hej hej sem mladej
připadá mi to děsný
ale začíná mi bejt
tohle město těsný

Až večer budu usínat
schoulím se do sebe
a budu vzpomínat
že měl jsem kdysi nebe

Nikdo už mi nezavolá
nikdo už mě nepohladí
všem lidem totiž
moje bytost vadí

Hej hej sem mladej
připadá mi to děsný
ale začíná mi bejt
tohle město těsný"""
# TOPOL, Filip. Russian mystic pop op. IV. - text. KaraokeTexty.cz [online]. [cit. 2026-03-03]. Dostupné z: https://www.karaoketexty.cz/texty-pisni/psi-vojaci/russian-mystic-pop-op-iv-188133

csfd1 = """Nádherné překvapení hned na začátku nového roku. 
V podstatě hned v uvodu, kdy se pomalu začne rozjíždět všem dobře známá znělka, nám Dunk názorně ukáže, že touhle cestou nepujde. 
Tam kde Rod Draka víceméně bere vše dobré od svého předchudce a jede tu linku pavučin intrik a politikaření, tak tady Ser Dunk jde úplně odlišnou cestou
 a je to přesně to co Westeros zoufale potřeboval. Zdá se že nás čeká zábavné dobrodružství o jednom rytíři a ne tak obyčejným panošovi. 
 Hlavní duo mi hned sedlo, humor by pro někoho mohl být suchý, ale já se těm vtípkům i rád zasmál. 
 Zatím je to teprve první epizoda a jako neznalec knižní předlohy sice uplně nevím co nás čeká za příběh, ale pokud si to udrží stejný tempo a 
 nebude se snažit být stejně velkolepý jako jeho dva starší sourozenci. Tak si myslím že to bude další povedený kousek
  který krásně zapadne do toho velkého světa a nebude se jevit jako zbytečný.""" 
#HORROREMS. Rytíř Sedmi království - Potulný rytíř (S01E01) [online]. 2026-01-20 [cit. 2026-02-25]. Uživatelská recenze k epizodě seriálu. Dostupné z: https://www.csfd.cz/film/1533816-rytir-sedmi-kralovstvi/1533821-potulny-rytir/recenze/ 

csfd2 = """Dejte to pryč, mně se z toho dělá mdlo... 
Solidní "předání žezla" v závěru epizody nezmění nic na tom, že tohle je bezduchý a stupidní kýbl hnoje, který ničí všechno, co se +/- do šesté epizody této série dařilo budovat. 
Trpěl jsem. Hodně jsem trpěl. 
Vrcholem seriálu pro mě byla čtvrtá epizoda s fantastickým Willem. 
Dál už nic neexistuje. Odmítám to. P.S.: Stejně jako někteří 5* nebudou mé hodnocení chápat, já nechápu to jejich. A to je fér. 
Každý máme právo na názor a já nakonec tu druhou hvězdu dám. V noci mě to vytočilo neskutečně, ale jelikož ne všichni zvládli čekat do dvou do rána, dal jsem si to finále ještě podruhé. 
Spokojený s tím zdaleka nejsem, ale když přivřu obě oči, přežít se to dalo. Kdo chce diskutovat, nechť mi hodí echo do zprávy""" 
#NEVKA. Stranger Things - Kapitola osmá: Nohama na zemi (S01E08) [online]. 2016-10-31 [cit. 2026-02-25]. Uživatelská recenze k epizodě seriálu. Dostupné z: https://www.csfd.cz/film/430582-stranger-things/1545807-kapitola-osma-nohama-na-zemi/recenze/?comment=6371728


# finetuned model
model_id = os.path.join(os.path.dirname(__file__), "FERNET-C5-CSFD-finetuned")
tokenizer_obj = AutoTokenizer.from_pretrained(model_id)
model_obj = AutoModelForSequenceClassification.from_pretrained(model_id)
id2label: dict = model_obj.config.id2label
model_obj.eval()


def extract_sentiment_scores(result):
  label_map = {
    "LABEL_0": "negative",
    "LABEL_1": "positive",
    "negative": "negative",
    "positive": "positive",
    "0": "negative",
    "1": "positive",
  }

  if hasattr(result, "logits"):
    probs = torch.softmax(result.logits, dim=-1)[0]
    sentiments = {}
    for idx, prob in enumerate(probs):
      raw_label = str(id2label.get(idx, str(idx)))
      normalized_label = label_map.get(raw_label, raw_label.lower())
      sentiments[normalized_label] = float(prob.item()) * 100
    return sentiments.get("negative", 0.0), sentiments.get("positive", 0.0)

  sentiments = {
    label_map.get(item["label"], item["label"].lower()): item["score"] * 100
    for item in result
  }
  return sentiments.get("negative", 0.0), sentiments.get("positive", 0.0)

# vytvoření tabulky pro výsledky
table = PrettyTable()
table.field_names = ["Text", "Negative", "Positive"]

# testování modelu a získání  výsledků
result = model_obj(**tokenizer_obj(trytext, return_tensors="pt", padding=True, truncation=True))
result2 = model_obj(**tokenizer_obj(trytext2, return_tensors="pt", padding=True, truncation=True))
result3 = model_obj(**tokenizer_obj(trytext3, return_tensors="pt", padding=True, truncation=True))
result4 = model_obj(**tokenizer_obj(csfd1, return_tensors="pt", padding=True, truncation=True))
result5 = model_obj(**tokenizer_obj(csfd2, return_tensors="pt", padding=True, truncation=True))

neg_score, pos_score = extract_sentiment_scores(result)
table.add_row(["Pozitivní text", f"{neg_score:.2f}%", f"{pos_score:.2f}%"])

neg_score, pos_score = extract_sentiment_scores(result2)
table.add_row(["Divný kníže", f"{neg_score:.2f}%", f"{pos_score:.2f}%"])

neg_score, pos_score = extract_sentiment_scores(result3)
table.add_row(["Russian mystic pop op. IV.", f"{neg_score:.2f}%", f"{pos_score:.2f}%"])

neg_score, pos_score = extract_sentiment_scores(result4)
table.add_row(["Pozitivní recenze", f"{neg_score:.2f}%", f"{pos_score:.2f}%"])

neg_score, pos_score = extract_sentiment_scores(result5)
table.add_row(["Negativní recenze", f"{neg_score:.2f}%", f"{pos_score:.2f}%"])

print(table)

# uložení výsledků do souboru
output_file = os.path.join(output_folder, f"tests-fine-tuned.txt")
with open(output_file, "w", encoding="utf-8") as f:
    f.write(str(table))