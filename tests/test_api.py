import numpy as np
import pandas as pd
import pytest

import notebook_reference as ref


# ---------------------------------------------------------------- API-contract
def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["boeken"] == 40 and body["referentiestudenten"] == 30


def test_new_user_gets_full_hybrid_via_profile_cf(client):
    r = client.post("/recommendations", json={"profiel": {"interesses": "voetbal"}})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "hybrid"
    assert any("vergelijkbaar leesprofiel" in n for n in body["opmerkingen"])
    assert all(a["voorspelde_beoordeling"] is not None or a["content_score"] is not None for a in body["aanbevelingen"])
    assert len(body["aanbevelingen"]) == 3
    assert body["aanbevelingen"][0]["titel"].startswith("Voetbal")
    assert "voetbal" in body["aanbevelingen"][0]["uitleg"]


def test_without_student_profiles_falls_back_to_content(plain_engine):
    out = plain_engine.recommend({"interesses": "voetbal"}, [], 3, False)
    assert out["model"] == "content-based" and out["aanbevelingen"][0]["titel"].startswith("Voetbal")


def test_profile_cf_not_used_when_rating_cf_works(engine):
    history = [{"cataloguscode": "CAT-0006", "beoordeling": 5, "interactietype": "geliket"},
               {"cataloguscode": "CAT-0007", "beoordeling": 5, "interactietype": "gelezen"},
               {"cataloguscode": "CAT-0001", "beoordeling": 1, "interactietype": "afgewezen"},
               {"cataloguscode": "CAT-0011", "beoordeling": 2, "interactietype": "bekeken"}]
    out = engine.recommend({"interesses": "ruimte"}, history, 3, False)
    assert out["model"] == "hybrid" and not any("vergelijkbaar leesprofiel" in n for n in out["opmerkingen"])


def test_hybrid_with_history_excludes_seen(client):
    history = [
        {"cataloguscode": "CAT-0006", "beoordeling": 5, "interactietype": "geliket"},   # ruimte
        {"cataloguscode": "CAT-0007", "beoordeling": 5, "interactietype": "gelezen"},   # ruimte
        {"cataloguscode": "CAT-0001", "beoordeling": 1, "interactietype": "afgewezen"}, # voetbal
        {"cataloguscode": "CAT-0011", "beoordeling": 2, "interactietype": "bekeken"},   # koken
    ]
    r = client.post("/recommendations", json={"profiel": {"interesses": "ruimte"}, "geschiedenis": history})
    body = r.json()
    codes = [a["cataloguscode"] for a in body["aanbevelingen"]]
    assert body["model"] == "hybrid"
    assert not set(codes) & {h["cataloguscode"] for h in history}
    titles = [a["titel"] for a in body["aanbevelingen"]]
    assert titles[0].startswith("Ruimte") and sum(t.startswith("Ruimte") for t in titles) >= 2  # interesse blijft leidend
    assert all(0 <= a["score"] <= 1 for a in body["aanbevelingen"])


def test_unknown_codes_are_ignored_with_note(client):
    r = client.post("/recommendations", json={
        "profiel": {"interesses": "koken"},
        "geschiedenis": [{"cataloguscode": "NIET-BESTAAND", "beoordeling": 5}],
    })
    assert r.status_code == 200
    assert any("onbekende" in n for n in r.json()["opmerkingen"])


def test_no_profile_is_rejected_with_clear_code(client):
    history = [{"cataloguscode": "CAT-0006", "beoordeling": 5, "interactietype": "geliket"},
               {"cataloguscode": "CAT-0007", "beoordeling": 4, "interactietype": "gelezen"}]
    cases = [
        {},                                                                   # helemaal niets
        {"profiel": {}},                                                      # leeg profiel
        {"profiel": {"interesses": "   ", "voorkeur_genre": "geen voorkeur"}},  # alleen lege waarden
        {"profiel": {"voorkeur_materiaaltype": "gemengd", "voorkeur_taal": "NL", "max_leestijd_min": 60}},
        {"geschiedenis": history},                                            # wel geschiedenis, geen profiel
    ]
    for body in cases:
        r = client.post("/recommendations", json=body)
        assert r.status_code == 422, body
        detail = r.json()["detail"]
        assert detail["code"] == "LEESPROFIEL_ONTBREEKT" and "leesprofiel" in detail["bericht"]


def test_minimal_profile_is_enough(client):
    for profile in ({"leesniveau": "3F"}, {"voorkeur_genre": "fictie"}, {"interesses": "koken"}):
        r = client.post("/recommendations", json={"profiel": profile})
        assert r.status_code == 200 and len(r.json()["aanbevelingen"]) == 3
        assert r.json()["model"] == "hybrid"  # ook met alleen een niveau, genre of interesse


def test_filters_and_relaxation(client):
    # niveau 3F: alle resultaten moeten 3F zijn
    body = client.post("/recommendations", json={"filters": True, "profiel": {"interesses": "natuur", "leesniveau": "3F"}}).json()
    assert body["aanbevelingen"] and all("3F" in a["niveau"] for a in body["aanbevelingen"])
    # onmogelijke leestijd: filter wordt losgelaten en dat staat in de opmerkingen
    body = client.post("/recommendations", json={"filters": True, "profiel": {"interesses": "natuur", "max_leestijd_min": 1}}).json()
    assert len(body["aanbevelingen"]) == 3
    assert any("leestijd" in n for n in body["opmerkingen"])
    # filters uit
    body = client.post("/recommendations", json={"filters": False, "profiel": {"interesses": "natuur", "max_leestijd_min": 1}}).json()
    assert len(body["aanbevelingen"]) == 3 and not any("filters" in n for n in body["opmerkingen"])


def test_validation_errors(client):
    assert client.post("/recommendations", json={"aantal": 0}).status_code == 422
    assert client.post("/recommendations", json={"geschiedenis": [{"cataloguscode": "x", "beoordeling": 9}]}).status_code == 422
    assert client.post("/recommendations", json={"geschiedenis": [{"cataloguscode": "x", "interactietype": "raar"}]}).status_code == 422


def test_similar_books(client):
    body = client.get("/books/CAT-0001/similar?aantal=3").json()
    assert body["bron"]["cataloguscode"] == "CAT-0001"
    assert len(body["gelijkaardig"]) == 3
    assert "CAT-0001" not in [b["cataloguscode"] for b in body["gelijkaardig"]]
    assert all(b["titel"].startswith("Voetbal") for b in body["gelijkaardig"])
    assert client.get("/books/NOPE/similar").status_code == 404


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "geheim")
    assert client.get("/health").status_code == 200
    valid = {"profiel": {"interesses": "koken"}}
    assert client.post("/recommendations", json=valid).status_code == 401
    assert client.post("/recommendations", json=valid, headers={"X-API-Key": "geheim"}).status_code == 200


# ---------------------------------------------------------------- equivalentie met de notebook
@pytest.mark.parametrize("seed", range(8))
def test_cf_foldin_matches_notebook_implementation(engine, seed):
    """Onze vectorisatie van user-based CF moet exact hetzelfde voorspellen als de notebookfunctie."""
    rng = np.random.default_rng(seed)
    train = pd.DataFrame(engine.matrix, index=["S{:03d}".format(i) for i in range(len(engine.matrix))], columns=engine.codes)
    items = rng.choice(len(engine.codes), size=int(rng.integers(3, 15)), replace=False)
    user_scores = {engine.codes[i]: float(rng.choice([1.5, 2.65, 3.8, 4.15, 5.0])) for i in items}

    row = pd.Series(np.nan, index=engine.codes, name="NEW")
    for code, score in user_scores.items():
        row[code] = score
    reference = ref.predict_user_based_scores(pd.concat([train, row.to_frame().T]), ["NEW"], ref.USER_SETTINGS)["NEW"]["Voorspelde score"]

    ours = pd.Series(engine._cf_predict(user_scores), index=engine.codes).dropna()
    assert set(ours.index) == set(reference.index)
    pd.testing.assert_series_equal(ours.sort_index(), reference.astype(float).sort_index(), check_names=False, atol=1e-9)
