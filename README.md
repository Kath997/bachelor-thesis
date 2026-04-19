toto je repozitář, ve kterém jsou zveřejněné zdrojové kódy mé bakalářské práce: Kvantitativní analýza básnických textů autorů Ivana Martina Jirouse a Ivana Wernische pomocí nástrojů a modulů jazyka Python, kompletní příloha je přiložena k bakalářské práci, tento repozitář slouží pouze ke zveřejnění zdrojových kódů, data a výsledky nejsou jeho obsahem



Pro správné fungování je třeba:

* stáhnout soubory Korpusu českého verše z [GitHubu](https://github.com/versotym/corpusCzechVerse) a vložit složku 'corpusCzechVerse-master' do složky ANALYZA a spustit '**predzpracmodel.py**' pro vytvoření souboru **lemmasstop.json,** a spustit '**KCV-styl.py**' pro vytvoření '**token-stylo.json**'
* stáhnout **lemmas.cbow-vectors-d500-w5-ns5.txt** a **lemmas.sg-vectors-d500-w5-ns5.txt** z [repozitáře LINDAT](https://lindat.mff.cuni.cz/repository/items/d072c85b-d205-4874-9871-5c38def1ae41) a vložit je do složky: ANALYZA\\GENSIM\\word2vec\\model
* stáhnout **train\_data\_csfd.csv** z [webových stránek Kaggle](https://www.kaggle.com/datasets/lowoncuties/czech-movie-review-csfd?select=train_data_csfd.csv) a vložit soubor do složky ANALYZA\\SENTIMENT
* použít **Python 3.12.9** mohou fungovat i jiné verze, ale byla testována tato
* nainstalovat **requirements.txt**



složka **ANALYZA**

* **data.py** = převod z formátu prostého textu do json do složky slovniky (očekává textová data ve formátu "\\n\\n\\n název básně \\n\\n báseň ...")
* **udpipe\_client.py** = morfologická anotace a lemmatizace textů pomocí udpipe a uložení dat do složky **lemma**
* **predzpracmodel.py** = vytažení lemmat z korpusu českého verše a uložení lemmat jednoho společného souboru **lemmasstop.json**
* **nazvy.json** = mapa jmen vstupních souborů a názvů básnických sbírek





* složka **GENSIM**

  * složka **lda** = obsahuje soubor pro test modelů
  * složka **lsa** = obsahuje soubor pro test modelů
  * **lda.py** = analýza lda
  * **ldamodelupdate.py** = obohacení natrénovaného modelu lda o analyzované sbírky
  * **lsi.py** = analýza lsi
  * **lsimodelupdate.py** = obohacení natrénovaného modelu lsi o analyzované sbírky
  * **modellda.py** trénování modelu lda na datech z KČV
  * **modellsi.py** = trénování modelu lsi na datech z KČV
  * **modeltfidf.py** = trénování modelu tfidf na datech z KČV
  * **multimodellda.py** = trénování lda modelu multicore metodou na datech z KČV
  * **tfidf.py** = analýza tfidf
  * **word2vecmodel.py** = trénování modelů word2vec na datech z KČV
  * **word2vec.py** = analýza word2vec + kmeans





* složka **STYLOMETRY**

  * složka **nejblizsi** = **datazkcv.py** = soubor pro získání dat z KČV na základě jména autora
  * **styl.py** = stylometrická analýza
  * **KCV-styl.py** = zpracování KČV pro potřeby stylometrické analýzy





* složka **SENTIMENT**

  * **finetune\_czech\_sentiment.py** = ladění modelu (instrukce pro spuštění jsou obsaženy v úvodním komentáři)
  * **sentiment\_tests.py** = testování laděného modelu
  * **sntmnt.py** = analýza sentimentu

