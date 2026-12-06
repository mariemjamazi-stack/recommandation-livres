import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

COLONNES = ["title", "authors", "categories", "description", "thumbnail"]


def nettoyer_donnees(brut):
    """Garde les colonnes utiles, nettoie les textes, supprime les livres
    sans titre ou sans catégorie et les doublons, puis construit les textes
    qui seront analysés (avec et sans la catégorie)."""
    livres = brut.copy()
    if "thumbnail" not in livres.columns:
        livres["thumbnail"] = ""
    livres = livres[COLONNES].copy()

    # Valeurs manquantes -> texte vide, puis suppression des espaces inutiles
    for col in COLONNES:
        livres[col] = livres[col].fillna("").astype(str).str.strip()

    # Un livre doit avoir au moins un titre et une catégorie
    livres = livres[(livres["title"] != "") & (livres["categories"] != "")]

    # Doublons : même titre ET mêmes auteurs
    livres = livres.drop_duplicates(subset=["title", "authors"]).reset_index(drop=True)

    # Les images en http peuvent être bloquées sur une page https
    livres["thumbnail"] = livres["thumbnail"].str.replace("http://", "https://", regex=False)

    # Texte analysé pour chaque livre
    auteurs = livres["authors"].str.replace(";", " ", regex=False)
    livres["texte"] = (
        livres["title"] + " " + auteurs + " "
        + livres["categories"] + " " + livres["description"]
    )
    livres["texte_sans_cat"] = (
        livres["title"] + " " + auteurs + " " + livres["description"]
    )
    return livres


def construire_matrice(livres, avec_categorie=True):
    """Transforme le texte de chaque livre en vecteur TF-IDF."""
    colonne = "texte" if avec_categorie else "texte_sans_cat"
    tfidf = TfidfVectorizer(stop_words="english", max_features=20000)
    return tfidf.fit_transform(livres[colonne])


def consulter_catalogue(livres, n=10, categorie=None):
    """Retourne les n premiers livres (filtre possible par catégorie)."""
    catalogue = livres
    if categorie:
        catalogue = livres[livres["categories"] == categorie]
    return catalogue.head(n)


def rechercher_livre(livres, critere, n=50):
    """Cherche un texte dans le titre, les auteurs ou la catégorie."""
    masque = (
        livres["title"].str.contains(critere, case=False, regex=False)
        | livres["authors"].str.contains(critere, case=False, regex=False)
        | livres["categories"].str.contains(critere, case=False, regex=False)
    )
    return livres[masque].head(n)


def trouver_livre(livres, titre):
    """Retourne la position du livre dont on donne le titre exact
    (sans tenir compte des majuscules), ou None s'il n'existe pas."""
    trouve = livres[livres["title"].str.lower() == titre.strip().lower()]
    if trouve.empty:
        return None
    return trouve.index[0]   # si plusieurs livres ont ce titre, on prend le premier


def recommander_par_index(livres, matrice, i, n=5):
    """Retourne les n livres les plus proches du livre à la position i,
    classés par similarité décroissante."""
    scores = cosine_similarity(matrice[i], matrice).flatten()
    # on exclut explicitement le livre lui-même
    indices = [j for j in scores.argsort()[::-1] if j != i][:n]

    resultat = livres.loc[indices, COLONNES].copy()
    resultat["similarite"] = scores[indices].round(3)
    return resultat.reset_index(drop=True)


def recommander(livres, matrice, titre, n=5):
    """Retourne les n livres les plus proches du livre choisi par son titre
    (None si le titre n'existe pas)."""
    i = trouver_livre(livres, titre)
    if i is None:
        return None
    return recommander_par_index(livres, matrice, i, n)
