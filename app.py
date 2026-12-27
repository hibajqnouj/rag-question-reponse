"""Démonstration. Lancer : streamlit run app.py"""
import joblib
import streamlit as st

from rag import METHODES, Chercheur, Generateur, charger_donnees


@st.cache_resource
def charger():
    passages = charger_donnees()[0]
    s = joblib.load("modeles.joblib")
    return passages, Chercheur(passages, s["alpha"], s["modele"]), Generateur()


st.title("Question-réponse avec RAG")
passages, chercheur, generateur = charger()

methode = st.selectbox("Méthode de recherche", METHODES, index=3)
k = st.slider("Nombre de passages", 1, 5, 3)
question = st.text_input("Question (en anglais)")

if question:
    ids = chercheur.chercher(question, methode, k)
    st.subheader("Réponse")
    st.write(generateur.repondre(question, [passages[i] for i in ids]))
    st.subheader("Sources")
    for n, i in enumerate(ids, 1):
        with st.expander(f"Passage {n}"):
            st.write(passages[i])
