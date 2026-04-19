import os
from gensim.models import LdaModel
from wordcloud import WordCloud
from matplotlib import pyplot as plt

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

model = LdaModel.load(os.path.join(os.path.dirname(__file__), "TESTS/model.50NAPCVD/ldamodel50NAPCVD.model"))
output_folder = os.path.join(os.path.dirname(__file__), "TESTS/model.50NAPCVD")

# Print témata s pravděpodobnostmi
for idx, topic in model.show_topics(num_topics=-1, num_words=10, formatted=False):
    print(f"Topic {idx}:")
    words = [word for word, prob in topic]
    print(", ".join(words))
    print()

# print všechny témata s pravděpodobnostmi pro každé slovo
print("\n--- Topics with probabilities ---\n")
for idx, topic in model.print_topics(num_topics=-1, num_words=10):
    print(f"Topic {idx}: {topic}\n")
# uložení témat do textového souboru
with open(os.path.join(output_folder, "topics_50NAVD_updated.txt"), "w") as f:
    for idx, topic in model.print_topics(num_topics=-1, num_words=10):
        f.write(f"Topic {idx}: {topic}\n\n")

for t in range(model.num_topics):
    plt.figure()
    plt.imshow(WordCloud(background_color='white').fit_words(dict(model.show_topic(t))))
    plt.axis("off")
    plt.title(f"Topic #{t}")
    plt.savefig(os.path.join(output_folder, f"model.50NAPCVD_topic_{t}.png")) 
    plt.close()