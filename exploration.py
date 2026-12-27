"""Analyse exploratoire de SQuAD. Lancer : python exploration.py"""
import os
import re

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

os.makedirs("figures", exist_ok=True)
df = load_dataset("rajpurkar/squad", split="validation").to_pandas()
passages = df.drop_duplicates("context")


def mots(t):
    return re.findall(r"\w+", t.lower())


def sauver(nom, titre):
    plt.title(titre)
    plt.tight_layout()
    plt.savefig(f"figures/{nom}.png", dpi=200)
    plt.show()
    plt.close()


# 1) Vue d'ensemble et qualité des données
print("Questions :", len(df))
print("Passages distincts :", len(passages))
print("Articles :", df.title.nunique())
print("Valeurs manquantes :", int(df[["title", "context", "question"]].isna().sum().sum()))
print("Questions en double :", int(df.question.duplicated().sum()))

# 2) Longueurs (en mots)
df["lg_question"] = df.question.map(lambda t: len(t.split()))
df["lg_reponse"] = df.answers.map(lambda a: len(a["text"][0].split()))
lg_passage = passages.context.map(lambda t: len(t.split()))
stats = pd.DataFrame({"passage": lg_passage.describe(),
                      "question": df.lg_question.describe(),
                      "reponse": df.lg_reponse.describe()}).round(1)
print(stats)

for serie, nom, titre in [(lg_passage, "eda_passages", "Longueur des passages"),
                          (df.lg_question, "eda_questions", "Longueur des questions"),
                          (df.lg_reponse, "eda_reponses", "Longueur des réponses")]:
    plt.figure(figsize=(8, 4))
    plt.hist(serie, bins=30)
    plt.xlabel("Nombre de mots")
    plt.ylabel("Effectif")
    sauver(nom, titre)

# 3) Répartition par article
for serie, nom, titre in [(df.title.value_counts(), "eda_questions_article", "Questions par article"),
                          (passages.title.value_counts(), "eda_passages_article", "Passages par article")]:
    print(titre, ": min", serie.min(), "max", serie.max())
    plt.figure(figsize=(8, 9))
    serie.sort_values().plot.barh(fontsize=7)
    plt.ylabel("")
    sauver(nom, titre)

# 4) Types de questions (premier mot interrogatif)
types = ["what", "who", "how", "when", "which", "where", "why"]
df["type"] = df.question.map(lambda q: next((m for m in mots(q) if m in types), "autre"))
repartition = df.type.value_counts()
print(repartition)
plt.figure(figsize=(8, 4))
repartition.plot.bar(rot=0)
plt.xlabel("")
sauver("eda_types", "Types de questions")

# 5) Recouvrement lexical question / passage
df["recouvrement"] = [len(set(mots(q)) & set(mots(c))) / len(set(mots(q)))
                      for q, c in zip(df.question, df.context)]
print("Recouvrement moyen :", round(df.recouvrement.mean(), 3))
plt.figure(figsize=(8, 4))
plt.hist(df.recouvrement, bins=20)
plt.xlabel("Part des mots de la question présents dans le passage")
sauver("eda_recouvrement", "Recouvrement lexical")