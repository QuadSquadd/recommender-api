"""Synthetische testdata: kleine catalogus + studenten met duidelijke smaken.

De echte data staat niet in de repo; met deze set testen we de volledige keten
(build_artifacts -> Engine -> API) zonder spaCy-model of internet.
"""
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.text import Lemmatizer
import build_artifacts

TOPICS = ["voetbal", "ruimte", "koken", "geschiedenis", "techniek", "natuur", "liefde", "misdaad"]
STOPWORDS = {"een", "over", "en", "de", "het", "voor", "met"}


def make_catalog():
    rows = []
    for t, topic in enumerate(TOPICS):
        for k in range(5):
            n = t * 5 + k + 1
            rows.append({
                "cataloguscode": "CAT-{:04d}".format(n),
                "Titel": "{} deel {}".format(topic.capitalize(), k + 1),
                "Auteur": "Auteur {};Co {}".format(n, n),
                "Korte omschrijving": "Een verhaal over {} en {}".format(topic, TOPICS[(t + k + 1) % len(TOPICS)] if k == 4 else topic),
                "trefwoorden": "{};{}".format(topic, "extra{}".format(k)),
                "genre": "fictie" if t % 2 == 0 else "informatief",
                "Niveau": "2F" if k % 2 == 0 else "3F",
                "Type materiaal": "boek" if k < 4 else "online artikel",
                "taal": "NL",
                "geschatte_leestijd_min": 40 + 20 * k + 10 * t,
                "leestijd_geschat": k == 3,
            })
    return pd.DataFrame(rows)


def make_interactions(catalog, n_students=30, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_students):
        favourite = TOPICS[s % len(TOPICS)]
        picks = rng.choice(len(catalog), size=11, replace=False)
        for p in picks:
            topic = catalog.loc[p, "trefwoorden"].split(";")[0]
            liked = topic == favourite
            rating = float(rng.choice([4, 5])) if liked else float(rng.choice([1, 2, 3]))
            rows.append({
                "student_id": "S{:03d}".format(s + 1),
                "cataloguscode": catalog.loc[p, "cataloguscode"],
                "interactietype": "geliket" if liked else str(rng.choice(["bekeken", "gelezen", "niet_afgemaakt"])),
                "beoordeling": rating if rng.random() > 0.1 else np.nan,
                "leespercentage": int(rng.integers(5, 100)),
            })
    return pd.DataFrame(rows)


def make_students(n_students=30):
    rows = []
    for s in range(n_students):
        favourite = TOPICS[s % len(TOPICS)]
        rows.append({"student_id": "S{:03d}".format(s + 1), "leesniveau": "2F" if s % 2 == 0 else "3F",
                     "interesses": favourite, "voorkeur_genre": "fictie" if s % 2 == 0 else "informatief",
                     "voorkeur_materiaaltype": "Boek"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("recommender")
    catalog = make_catalog()
    catalog.to_csv(root / "cleaned_Leesmateriaal.csv", index=False)
    make_interactions(catalog).to_csv(root / "cleaned_Interacties.csv", index=False)
    make_students().to_csv(root / "cleaned_Student.csv", index=False)
    out = root / "artifacts"
    build_artifacts.build(root / "cleaned_Leesmateriaal.csv", root / "cleaned_Interacties.csv", out,
                          lemmatizer=Lemmatizer("simple"), stopwords=STOPWORDS,
                          students_csv=root / "cleaned_Student.csv")
    # zelfde data, maar zonder studentprofielen (dan is er geen CF op profielgelijkenis)
    build_artifacts.build(root / "cleaned_Leesmateriaal.csv", root / "cleaned_Interacties.csv", root / "artifacts_plain",
                          lemmatizer=Lemmatizer("simple"), stopwords=STOPWORDS)
    return out


@pytest.fixture(scope="session")
def plain_engine(artifacts_dir):
    from app.recommender import Engine
    return Engine.load(artifacts_dir.parent / "artifacts_plain", lemmatizer=Lemmatizer("simple"))


@pytest.fixture(scope="session")
def engine(artifacts_dir):
    from app.recommender import Engine
    return Engine.load(artifacts_dir, lemmatizer=Lemmatizer("simple"))


@pytest.fixture()
def client(artifacts_dir, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("RECOMMENDER_LEMMATIZER", "simple")
    monkeypatch.delenv("API_KEY", raising=False)
    from app.main import app
    with TestClient(app) as c:
        yield c
