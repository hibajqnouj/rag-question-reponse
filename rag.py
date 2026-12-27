"""Données, stratégies de recherche (retrieval + reranking) et génération."""
import random
import re

import numpy as np
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

METHODES = ["bm25", "dense", "hybride", "rerank", "appris"]


def charger_donnees(n_train=600, n_val=300, n_test=500, seed=42):
    """SQuAD : passages + questions, séparées PAR ARTICLE (pas de fuite)."""
    ds = load_dataset("rajpurkar/squad", split="validation")
    passages = list(dict.fromkeys(ds["context"]))  # supprime les doublons
    position = {p: i for i, p in enumerate(passages)}

    titres = sorted(set(ds["title"]))
    random.Random(seed).shuffle(titres)
    a, b = int(0.6 * len(titres)), int(0.8 * len(titres))
    groupes = [(titres[:a], n_train), (titres[a:b], n_val), (titres[b:], n_test)]

    jeux = []
    for liste, n in groupes:
        garder = set(liste)
        lignes = [x for x in ds if x["title"] in garder]
        random.Random(seed).shuffle(lignes)
        jeux.append([{"question": x["question"],
                      "reponses": x["answers"]["text"],
                      "passage": position[x["context"]]} for x in lignes[:n]])
    return passages, jeux[0], jeux[1], jeux[2]


def mots(texte):
    return re.findall(r"\w+", texte.lower())


def normaliser(s):
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


class Chercheur:
    def __init__(self, passages, alpha=0.5, modele=None):
        self.passages = passages
        self.alpha = alpha    # poids du dense dans l'hybride
        self.modele = modele  # régression logistique (méthode "appris")
        self.bm25 = BM25Okapi([mots(p) for p in passages])
        self.encodeur = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.vecteurs = self.encodeur.encode(passages, normalize_embeddings=True)
        self.cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def scores_bm25(self, q):
        return normaliser(self.bm25.get_scores(mots(q)))

    def scores_dense(self, q):
        v = self.encodeur.encode(q, normalize_embeddings=True)
        return normaliser(self.vecteurs @ v)

    def candidats(self, q, n=20):
        """Top n hybride, avec 3 variables : bm25, dense, cross-encoder."""
        b, d = self.scores_bm25(q), self.scores_dense(q)
        ids = np.argsort(-(self.alpha * d + (1 - self.alpha) * b))[:n]
        c = self.cross.predict([(q, self.passages[i]) for i in ids])
        return ids, np.column_stack([b[ids], d[ids], c])

    def chercher(self, q, methode="rerank", k=10):
        if methode == "bm25":
            s = self.scores_bm25(q)
        elif methode == "dense":
            s = self.scores_dense(q)
        elif methode == "hybride":
            s = self.alpha * self.scores_dense(q) + (1 - self.alpha) * self.scores_bm25(q)
        else:
            ids, X = self.candidats(q)
            s = X[:, 2] if methode == "rerank" else self.modele.predict_proba(X)[:, 1]
            return [int(i) for i in ids[np.argsort(-s)][:k]]
        return [int(i) for i in np.argsort(-s)[:k]]


class Generateur:
    def __init__(self, nom="google/flan-t5-base"):
        self.tok = AutoTokenizer.from_pretrained(nom)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(nom)

    def repondre(self, question, contextes):
        texte = "\n".join(contextes)
        if texte:
            prompt = f"Answer using the context.\nQuestion: {question}\nContext: {texte}\nAnswer:"
        else:
            prompt = f"Question: {question}\nAnswer:"
        # La question est placée avant le contexte : elle n'est pas tronquée
        x = self.tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        y = self.model.generate(**x, max_new_tokens=40)
        return self.tok.decode(y[0], skip_special_tokens=True)
