import os
from pydoc_data import topics
from gensim.models import LsiModel
from wordcloud import WordCloud
from matplotlib import pyplot as plt

import logging
logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)

model = LsiModel.load(os.path.join(os.path.dirname(__file__), "model50/lsamodel50.model"))
output_folder = os.path.join(os.path.dirname(__file__), "model50")

# Print all topics with their top words
for idx, topic in model.show_topics(num_topics=-1, num_words=10, formatted=False):
    print(f"Topic {idx}:")
    words = [word for word, prob in topic]
    print(", ".join(words))
    print()

# Alternative: Print topics with probabilities
print("\n--- Topics with probabilities ---\n")
for idx, topic in model.print_topics(num_topics=-1, num_words=10):
    print(f"Topic {idx}: {topic}\n")
# save topics to a text file
with open(os.path.join(output_folder, "topics_50NAVD_updated.txt"), "w") as f:
    for idx, topic in model.print_topics(num_topics=-1, num_words=10):
        f.write(f"Topic {idx}: {topic}\n\n")

for t in range(model.num_topics):
    plt.figure()
    plt.imshow(WordCloud(background_color='white').fit_words(dict(model.show_topic(t))))
    plt.axis("off")
    plt.title(f"Topic #{t}")
    plt.savefig(os.path.join(output_folder, f"model50_topic_{t}.png")) 
    plt.close()