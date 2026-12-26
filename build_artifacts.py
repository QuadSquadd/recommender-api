"""Bouwt de artifacts waarmee de API draait. Eenmalig draaien (en opnieuw bij nieuwe data).

    python build_artifacts.py --data-dir data --out artifacts

Verwacht in --data-dir de bestanden die de notebook al schrijft:
    cleaned_Leesmateriaal.csv   (catalogus, na hoofdstuk 1)
    cleaned_Interacties.csv     (interacties, met interactietype/beoordeling)
    cleaned_Student.csv         (optioneel: profielen van de referentiestudenten, voor CF op profielgelijkenis)

Het model wordt getraind op ALLE interacties (de notebook hield voor de evaluatie
een validatie- en eindtestset achter; voor productie is dat niet meer nodig).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from app import config
from app.recommender import interaction_scores
from app.text import Lemmatizer, TextPreprocessor

CATALOG_COLUMNS = [
    "cataloguscode", "Titel", "Auteur", "Korte omschrijving", "Type materiaal", "Niveau",
    "genre", "taal", "geschatte_leestijd_min", "leestijd_geschat", "trefwoorden",
]
REQUIRED_CATALOG = ["cataloguscode", "Titel", "Niveau", "Type materiaal", "genre", "taal",
                    "geschatte_leestijd_min", *config.CONTENT_TEXT_FIELDS]
REQUIRED_INTERACTIONS = ["student_id", "cataloguscode", "interactietype", "beoordeling"]


def dutch_stopwords() -> set[str]:
    import nltk
    from nltk.corpus import stopwords

    try:
        return set(stopwords.words("dutch"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("dutch"))


def build(catalog_csv, interactions_csv, out_dir, lemmatizer: Lemmatizer | None = None, stopwords=None,
          students_csv=None) -> dict:
    settings = config.build_settings()
    lemmatizer = lemmatizer or Lemmatizer()
    stopwords = dutch_stopwords() if stopwords is None else set(stopwords)
    preprocess = TextPreprocessor(stopwords, lemmatizer)

    # ---- catalogus + TF-IDF -------------------------------------------------
    catalog = pd.read_csv(catalog_csv)
    missing = [c for c in REQUIRED_CATALOG if c not in catalog.columns]
    if missing:
        raise KeyError("Ontbrekende catalogusvelden: {}".format(missing))
    catalog = catalog.dropna(subset=["cataloguscode"]).copy()
    catalog["cataloguscode"] = catalog["cataloguscode"].astype(str)
    duplicates = int(catalog["cataloguscode"].duplicated().sum())
    if duplicates:
        print("Let op: {} dubbele cataloguscodes; eerste exemplaar blijft.".format(duplicates))
        catalog = catalog.drop_duplicates("cataloguscode")
    catalog = catalog.reset_index(drop=True)
    for column in CATALOG_COLUMNS:
        if column not in catalog.columns:
            catalog[column] = pd.NA

    raw_text = catalog[config.CONTENT_TEXT_FIELDS].fillna("").astype(str).agg(" ".join, axis=1)
    cb_text = raw_text.map(preprocess)
    if not cb_text.str.strip().any():
        raise ValueError("Alle catalogusteksten zijn leeg na opschoning; controleer de kolommen.")
    vectorizer = TfidfVectorizer()
    item_vectors = vectorizer.fit_transform(cb_text)
    codes = catalog["cataloguscode"].tolist()

    # ---- interacties -> student x boek-matrix -------------------------------
    interactions = pd.read_csv(interactions_csv)
    missing = [c for c in REQUIRED_INTERACTIONS if c not in interactions.columns]
    if missing:
        raise KeyError("Ontbrekende interactievelden: {}".format(missing))
    interactions["student_id"] = interactions["student_id"].astype(str)
    interactions["cataloguscode"] = interactions["cataloguscode"].astype(str)
    unknown_types = set(interactions["interactietype"].dropna().unique()) - set(config.INTERACTION_TYPE_SCORES)
    if unknown_types:
        raise ValueError("Onbekende interactietypes: {}".format(sorted(unknown_types)))
    interactions["intscore"] = interaction_scores(
        interactions["interactietype"], interactions["beoordeling"], settings
    ).to_numpy()
    pairs = (
        interactions.dropna(subset=["intscore"])
        .groupby(["student_id", "cataloguscode"], as_index=False)["intscore"].mean()
    )
    outside = int((~pairs["cataloguscode"].isin(codes)).sum())
    if outside:
        print("Let op: {} interactiepaar/paren met een code die niet in de catalogus staat; genegeerd.".format(outside))
    matrix = pairs.pivot(index="student_id", columns="cataloguscode", values="intscore").reindex(columns=codes)
    matrix = matrix.sort_index()

    # ---- populariteit (alleen als terugval zonder enig signaal) -------------
    prior = settings["popularity_prior"]
    global_mean = float(pairs["intscore"].mean())
    stats = pairs.groupby("cataloguscode")["intscore"].agg(["sum", "count"]).reindex(codes).fillna(0.0)
    popularity = (stats["sum"] + prior * global_mean) / (stats["count"] + prior)

    # ---- profielen van de referentiestudenten (voor CF op profielgelijkenis) ---
    student_profiles = None
    if students_csv is not None and Path(students_csv).exists():
        students = pd.read_csv(students_csv)
        students["student_id"] = students["student_id"].astype(str)
        students = students.drop_duplicates("student_id").set_index("student_id")
        columns = ["leesniveau", "voorkeur_genre", "voorkeur_materiaaltype", "interesses"]
        student_profiles = [
            {c: (None if sid not in students.index or pd.isna(students.at[sid, c]) else str(students.at[sid, c]))
             for c in columns}
            for sid in matrix.index
        ]

    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "books": len(codes),
        "reference_students": int(matrix.shape[0]),
        "rated_pairs": int(len(pairs)),
        "matrix_coverage": round(float(matrix.notna().to_numpy().mean()), 4),
        "sklearn_version": sklearn.__version__,
        "lemmatizer": lemmatizer.mode,
        "profile_cf": student_profiles is not None,
    }
    bundle = {
        "settings": settings,
        "meta": meta,
        "catalog": catalog[CATALOG_COLUMNS],
        "cb_text": cb_text.tolist(),
        "vectorizer": vectorizer,
        "item_vectors": item_vectors,
        "student_item": matrix.to_numpy(dtype=float),
        "student_ids": matrix.index.tolist(),
        "student_profiles": student_profiles,
        "popularity": popularity.to_numpy(dtype=float),
        "stopwords": sorted(stopwords),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "model.joblib", compress=3)
    (out_dir / "meta.json").write_text(json.dumps({**meta, "settings": settings}, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    meta = build(data_dir / "cleaned_Leesmateriaal.csv", data_dir / "cleaned_Interacties.csv", args.out,
                 students_csv=data_dir / "cleaned_Student.csv")
    print("Klaar. Artifacts in '{}':".format(args.out))
    for key, value in meta.items():
        print("  {}: {}".format(key, value))
    return 0


if __name__ == "__main__":
    sys.exit(main())
