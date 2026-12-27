# Système RAG pour la question-réponse

Étude comparative des stratégies de récupération et de réordonnancement.

## Installation
    pip install -r requirements.txt

## Exécution
    python exploration.py        # analyse exploratoire
    python evaluer.py            # entraînement et évaluation
    python -m streamlit run app.py   # démonstration

## Données
SQuAD v1.1, partie validation (Hugging Face : rajpurkar/squad).
Préparation : suppression des passages en double, puis séparation des
questions par article (60 % train, 20 % validation, 20 % test), graine 42.

## Résultats (500 questions de test)
| Méthode | Recall@1 | MRR@10 |
|---|---|---|
| dense | 0,632 | 0,738 |
| bm25 | 0,724 | 0,797 |
| hybride | 0,760 | 0,830 |
| appris | 0,814 | 0,876 |
| rerank | 0,844 | 0,895 |

## Fichiers
- exploration.py : analyse exploratoire
- rag.py : données, recherche, réordonnancement, génération
- evaluer.py : réglage, métriques, erreurs
- app.py : interface Streamlit

