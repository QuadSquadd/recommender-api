"""Instellingen van de recommender.

De tekstvariant komt uit de validatie in de notebook. Bonussen, mengverhouding en populariteitsgewicht
zijn bijgesteld op basis van de evaluatie van de API-route (EVALUATIE.md); de waarden van de notebook
staan erbij vermeld.
Het buildscript schrijft deze waarden mee in de artifacts, zodat de API
altijd draait met de instellingen waarmee het model gebouwd is.
"""

# --- Content-based (gekozen op validatie: variant 'zonder_genre') -----------
CONTENT_VARIANT = "zonder_genre"
CONTENT_TEXT_FIELDS = ["Korte omschrijving", "trefwoorden"]
# notebook: genre- en typebonus 0.05, mix 75% content, geen niveaubonus
BONUS_GENRE = 0.15
BONUS_TYPE = 0.15
PROFILE_WEIGHT = 2          # interesses tellen dubbel mee in het profiel
# Zachte bonus voor boeken die bij het leesniveau passen (notebook: alleen een hard filter).
BONUS_NIVEAU = 0.3
POSITIVE_FROM = 3.5         # intscore vanaf waar een boek als 'positief' telt

# --- Hybride (notebook: 75% content; evaluatie van de API-route: 50/50, zie EVALUATIE.md) ---
HYBRID_CONTENT_WEIGHT = 0.5
# Alleen voor gebruikers zonder bruikbare CF (nieuw / te weinig overlap): deel populariteit in de score.
# Bewust laag: hogere waarden geven iedereen dezelfde boeken (zie EVALUATIE.md).
COLD_START_POPULARITY_WEIGHT = 0.2

# --- Interactiescore (zonder leespercentage, zoals in de CF-evaluatie) ------
INTERACTION_TYPE_SCORES = {
    "geliket": 5.0,
    "opgeslagen": 4.0,
    "gelezen": 3.0,
    "bekeken": 2.0,
    "niet_afgemaakt": 1.0,
    "afgewezen": 1.0,
}
SCORE_WEIGHTS = {"inttype": 0.35, "beoordeling": 0.50}

# --- User-based collaborative filtering -------------------------------------
USER_CF_SETTINGS = {
    "n_neighbors": 10,
    "min_item_support": 1,
    "similarity_shrinkage": 10,
    "only_positive_neighbors": True,
}

# --- CF op profielgelijkenis (voor gebruikers zonder eigen beoordelingen) ----
# Zonder beoordelingen kan klassieke user-based CF niet rekenen. Dan zijn de "buren" de referentiestudenten
# met het meest vergelijkbare leesprofiel (niveau, interesses, genre, type); hun beoordelingen voeden de CF-helft.
PROFILE_CF_SETTINGS = {
    "enabled": True,
    "n_neighbors": 10,
    "weights": {"niveau": 0.4, "interesses": 0.3, "genre": 0.15, "type": 0.15},
}

# --- Populariteit (alleen als terugval zonder enig signaal) -----------------
POPULARITY_PRIOR = 3

# --- NLP --------------------------------------------------------------------
SPACY_MODEL = "nl_core_news_lg"


def build_settings() -> dict:
    """Alles wat het model nodig heeft om zich gelijk te gedragen als bij het bouwen."""
    return {
        "content_variant": CONTENT_VARIANT,
        "content_text_fields": list(CONTENT_TEXT_FIELDS),
        "profile_uses_genre": "genre" in CONTENT_TEXT_FIELDS,
        "bonus_genre": BONUS_GENRE,
        "bonus_type": BONUS_TYPE,
        "bonus_niveau": BONUS_NIVEAU,
        "profile_weight": PROFILE_WEIGHT,
        "positive_from": POSITIVE_FROM,
        "hybrid_content_weight": HYBRID_CONTENT_WEIGHT,
        "cold_start_popularity_weight": COLD_START_POPULARITY_WEIGHT,
        "user_cf": dict(USER_CF_SETTINGS),
        "profile_cf": {**PROFILE_CF_SETTINGS, "weights": dict(PROFILE_CF_SETTINGS["weights"])},
        "score_weights": dict(SCORE_WEIGHTS),
        "interaction_type_scores": dict(INTERACTION_TYPE_SCORES),
        "popularity_prior": POPULARITY_PRIOR,
    }
