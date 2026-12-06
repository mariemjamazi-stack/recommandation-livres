import pandas as pd
import streamlit as st
from fonctions import (
    nettoyer_donnees, construire_matrice, consulter_catalogue,
    rechercher_livre, recommander_par_index,
)

st.set_page_config(page_title="Recommandation de livres", page_icon="📚", layout="wide")

LIVRES_PAR_LIGNE = 5


@st.cache_resource
def charger_modele(chemin="books.csv"):
    livres = nettoyer_donnees(pd.read_csv(chemin))
    return livres, construire_matrice(livres)


def afficher_carte(livre, similarite=None):
    if livre["thumbnail"]:
        st.image(livre["thumbnail"], width=140)
    else:
        st.caption("📕 Pas d'image disponible")

    st.markdown(f"**{livre['title']}**")
    if livre["authors"]:
        st.caption(livre["authors"].replace(";", ", "))
    st.caption(f"Catégorie : {livre['categories']}")
    if similarite is not None:
        st.write(f"Similarité : {similarite:.0%}")

    with st.expander("Détails"):
        st.write(livre["description"] or "Description non renseignée.")


def afficher_grille(df, avec_similarite=False):
    for debut in range(0, len(df), LIVRES_PAR_LIGNE):
        colonnes = st.columns(LIVRES_PAR_LIGNE)
        for colonne, (_, livre) in zip(colonnes, df.iloc[debut:debut + LIVRES_PAR_LIGNE].iterrows()):
            with colonne:
                afficher_carte(livre, livre["similarite"] if avec_similarite else None)


st.title("📚 Système de recommandation de livres")

try:
    livres, matrice = charger_modele()
except FileNotFoundError:
    st.error("Le fichier books.csv est introuvable. Placez-le dans le même dossier que app.py.")
    st.stop()

onglet_reco, onglet_catalogue = st.tabs(["Recommandations", "Catalogue"])

with onglet_reco:
    critere = st.text_input("Rechercher un livre (titre, auteur ou catégorie)", key="critere")

    if critere.strip():
        resultats = rechercher_livre(livres, critere.strip())
        if resultats.empty:
            st.warning("Ce livre n'existe pas dans le catalogue.")
        else:
            i = st.selectbox(
                "Choisissez un livre",
                resultats.index.tolist(),
                format_func=lambda idx: f"{livres.loc[idx, 'title']} - {livres.loc[idx, 'authors'] or 'auteur inconnu'}",
                key="choix",
            )
            nb = st.slider("Nombre de recommandations", 1, 10, 5, key="nb")
            if st.button("Recommander", type="primary"):
                st.session_state["reco"] = (livres.loc[i], recommander_par_index(livres, matrice, i, nb))

    if "reco" in st.session_state:
        livre_choisi, recommandations = st.session_state["reco"]
        st.divider()
        st.subheader("Livre choisi")
        afficher_carte(livre_choisi)
        st.subheader("Livres recommandés")
        afficher_grille(recommandations, avec_similarite=True)

with onglet_catalogue:
    categories = ["Toutes"] + livres["categories"].value_counts().head(30).index.tolist()
    categorie = st.selectbox("Filtrer par catégorie", categories, key="categorie")
    nb_livres = st.slider("Nombre de livres affichés", 5, 50, 10, step=5, key="nb_livres")

    afficher_grille(consulter_catalogue(
        livres, n=nb_livres, categorie=None if categorie == "Toutes" else categorie))
