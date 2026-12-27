"""Entraînement, réglage, évaluation et analyse. Lancer : python evaluer.py"""
import re
import string
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from rag import METHODES, Chercheur, Generateur, charger_donnees

passages, train, val, test = charger_donnees()
chercheur = Chercheur(passages)


def rang(ids, bon):
    return ids.index(bon) + 1 if bon in ids else 0


def mrr(methode, jeu):
    rangs = [rang(chercheur.chercher(x["question"], methode), x["passage"]) for x in jeu]
    return np.mean([1 / r if r else 0 for r in rangs])


def variables(jeu):
    X, y = [], []
    for x in jeu:
        ids, v = chercheur.candidats(x["question"])
        X.extend(v)
        y.extend(int(i == x["passage"]) for i in ids)
    return np.array(X), np.array(y)


# 1) Réglage de alpha sur la VALIDATION
scores = {}
for a in [0.1, 0.3, 0.5, 0.7, 0.9]:
    chercheur.alpha = a
    scores[a] = mrr("hybride", val)
chercheur.alpha = max(scores, key=scores.get)
print("MRR validation par alpha :", scores, "-> choisi :", chercheur.alpha)

# 2) Reranker appris sur le TRAIN
X, y = variables(train)
chercheur.modele = LogisticRegression(class_weight="balanced").fit(X, y)
joblib.dump({"alpha": chercheur.alpha, "modele": chercheur.modele}, "modeles.joblib")

# 3) Interprétabilité : importance par permutation (validation)
Xv, yv = variables(val)
imp = permutation_importance(chercheur.modele, Xv, yv, scoring="average_precision",
                             n_repeats=10, random_state=42)
importance = pd.DataFrame({"variable": ["bm25", "dense", "cross_encoder"],
                           "importance": imp.importances_mean,
                           "ecart_type": imp.importances_std})
print(importance)
importance.to_csv("importance.csv", index=False)

# 4) Évaluation de la recherche sur le TEST
details, lignes, rr = [], [], {}
for m in METHODES:
    rangs, temps = [], []
    for x in test:
        debut = time.perf_counter()
        ids = chercheur.chercher(x["question"], m)
        temps.append(time.perf_counter() - debut)
        rangs.append(rang(ids, x["passage"]))
        details.append({"methode": m, "question": x["question"], "rang": rangs[-1]})
    r = np.array(rangs)
    rr[m] = np.where(r > 0, 1 / np.maximum(r, 1), 0)
    lignes.append({"methode": m,
                   "Recall@1": np.mean(r == 1),
                   "Recall@5": np.mean((r > 0) & (r <= 5)),
                   "MRR@10": rr[m].mean(),
                   "nDCG@10": np.mean(np.where(r > 0, 1 / np.log2(np.maximum(r, 1) + 1), 0)),
                   "latence_ms": 1000 * np.mean(temps)})

# Intervalles de confiance à 95 % (bootstrap apparié)
tirages = np.random.default_rng(42).integers(0, len(test), (2000, len(test)))
for ligne in lignes:
    m = ligne["methode"]
    for nom, v in [("MRR", rr[m]), ("gain_vs_bm25", rr[m] - rr["bm25"])]:
        bas, haut = np.percentile(v[tirages].mean(axis=1), [2.5, 97.5])
        ligne[f"IC95_{nom}"] = f"[{bas:.3f} ; {haut:.3f}]"

resultats = pd.DataFrame(lignes)
print(resultats.to_string(index=False))
resultats.to_csv("resultats_recherche.csv", index=False)

# 5) Analyse des erreurs : bon passage absent du top 10
details = pd.DataFrame(details)
details[details.rang == 0].to_csv("erreurs.csv", index=False)


# 6) Évaluation des réponses générées
def nettoyer(t):
    t = "".join(c for c in t.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", t).split()


def f1(pred, vraie):
    p, v = nettoyer(pred), nettoyer(vraie)
    commun = sum((Counter(p) & Counter(v)).values())
    if not commun:
        return 0.0
    precision, rappel = commun / len(p), commun / len(v)
    return 2 * precision * rappel / (precision + rappel)


generateur = Generateur()
lignes = []
for m in ["sans_rag"] + METHODES:
    em, scores_f1 = [], []
    for x in test[:150]:
        ids = [] if m == "sans_rag" else chercheur.chercher(x["question"], m, k=3)
        rep = generateur.repondre(x["question"], [passages[i] for i in ids])
        em.append(max(nettoyer(rep) == nettoyer(v) for v in x["reponses"]))
        scores_f1.append(max(f1(rep, v) for v in x["reponses"]))
    lignes.append({"methode": m, "Exact_Match": np.mean(em), "F1": np.mean(scores_f1)})

generation = pd.DataFrame(lignes)
print(generation.to_string(index=False))
generation.to_csv("resultats_generation.csv", index=False)
