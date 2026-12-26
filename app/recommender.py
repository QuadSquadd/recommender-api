"""Hybride recommender (user-based CF + content-based), omgezet van de notebook.

Verschillen met de notebook:
- De API is stateless: het profiel en de leesgeschiedenis komen uit het request.
  De studenten uit de dataset vormen alleen de referentiepopulatie voor CF.
- Alles wat zwaar is (TF-IDF, studentmatrix) wordt vooraf gebouwd en hier geladen.
- Nieuw t.o.v. de notebook: `similar()` (boeken die lijken op een bepaald boek).
"""
from __future__ import annotations

import copy
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config
from .text import Lemmatizer, TextPreprocessor

EMPTY_PREFERENCES = {"", "nan", "none", "geen voorkeur", "gemengd"}
LANGUAGE_ALIASES = {"nederlands": "nl", "engels": "en"}
ALL_FILTERS = ("niveau", "taal", "leestijd")
# Als er te weinig resultaten overblijven laten we filters los, in deze volgorde.
FILTER_STAGES = [("niveau", "taal", "leestijd"), ("niveau", "taal"), ("niveau",), ()]


# --------------------------------------------------------------------------- helpers
def niveau_tokens(value) -> frozenset:
    """Zet waarden zoals '2F/3F' om in losse niveau-labels."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return frozenset()
    return frozenset(t for t in re.split(r"[\s/,;-]+", str(value).strip().upper()) if t)


def niveau_compatibel(student_niveau, materiaal_niveaus) -> bool:
    student_tokens = niveau_tokens(student_niveau)
    return not student_tokens or bool(student_tokens & materiaal_niveaus)


def clean_preference(value) -> str:
    value = "" if value is None or (not isinstance(value, str) and pd.isna(value)) else str(value).strip()
    return "" if value.casefold() in EMPTY_PREFERENCES else value


def has_usable_profile(profile: dict | None) -> bool:
    """Is er iets om een leesprofiel op te baseren? Taal en leestijd alleen tellen niet als profiel."""
    profile = profile or {}
    return any(
        clean_preference(profile.get(field))
        for field in ("interesses", "voorkeur_genre", "leesniveau", "voorkeur_materiaaltype")
    )


def normalise_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.casefold()


def interaction_scores(types: pd.Series, ratings: pd.Series, settings: dict | None = None) -> pd.Series:
    """Gewogen interactiescore (1-5); ontbrekende signalen tellen niet mee (zoals in de notebook)."""
    type_scores = (settings or {}).get("interaction_type_scores", config.INTERACTION_TYPE_SCORES)
    score_weights = (settings or {}).get("score_weights", config.SCORE_WEIGHTS)
    inputs = pd.DataFrame(
        {
            "inttype": pd.Series(types).map(type_scores),
            "beoordeling": pd.to_numeric(pd.Series(ratings), errors="coerce"),
        }
    )
    weights = pd.Series(score_weights, dtype="float64")
    values = inputs.loc[:, weights.index]
    weighted_sum = values.mul(weights, axis="columns").sum(axis=1, min_count=1)
    available = values.notna().mul(weights, axis="columns").sum(axis=1)
    return weighted_sum.div(available.where(available > 0))


def minmax(values: np.ndarray) -> np.ndarray:
    """Schaal naar 0-1 over de beschikbare waarden; ontbrekende waarden worden 0."""
    out = np.zeros(len(values), dtype=float)
    ok = np.isfinite(values)
    if not ok.any():
        return out
    low, high = values[ok].min(), values[ok].max()
    out[ok] = (values[ok] - low) / (high - low) if high > low else 0.5
    return out


def _py(value):
    """NumPy/pandas-waarde -> gewone Python-waarde (NaN wordt None)."""
    if value is None:
        return None
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


# --------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, bundle: dict, lemmatizer: Lemmatizer):
        self.settings = bundle["settings"]
        self.meta = bundle["meta"]
        self.catalog = bundle["catalog"].reset_index(drop=True)
        self.cb_text = np.asarray(bundle["cb_text"], dtype=object)
        self.vectorizer = bundle["vectorizer"]
        self.item_vectors = bundle["item_vectors"].tocsr()
        self.terms = self.vectorizer.get_feature_names_out()
        self.matrix = np.asarray(bundle["student_item"], dtype=float)  # studenten x boeken
        self.popularity = np.asarray(bundle["popularity"], dtype=float)
        self.preprocess = TextPreprocessor(bundle["stopwords"], lemmatizer)

        self.codes = self.catalog["cataloguscode"].astype(str).to_numpy()
        self.positions = {code: i for i, code in enumerate(self.codes)}
        self.item_levels = self.catalog["Niveau"].map(niveau_tokens).to_numpy()
        self.item_genres = normalise_series(self.catalog["genre"]).to_numpy()
        self.item_types = normalise_series(self.catalog["Type materiaal"]).to_numpy()
        self.item_languages = normalise_series(self.catalog["taal"]).to_numpy()
        self.reading_times = pd.to_numeric(self.catalog["geschatte_leestijd_min"], errors="coerce").to_numpy()
        if "leestijd_geschat" in self.catalog:
            marker = self.catalog["leestijd_geschat"]
            self.has_estimate_marker = bool(marker.notna().any())
            self.estimated_time = marker.fillna(False).astype(bool).to_numpy()
        else:
            self.has_estimate_marker = False
            self.estimated_time = np.zeros(len(self.catalog), dtype=bool)

        profiles = bundle.get("student_profiles")
        self.student_profiles = None
        if profiles is not None:
            def phrases(value):
                value = clean_preference(value)
                return frozenset(p.strip().casefold() for p in re.split(r"[,;]", value) if p.strip())

            self.student_profiles = {
                "niveau": [niveau_tokens(p.get("leesniveau")) for p in profiles],
                "interesses": [phrases(p.get("interesses")) for p in profiles],
                "genre": [clean_preference(p.get("voorkeur_genre")).casefold() for p in profiles],
                "type": [clean_preference(p.get("voorkeur_materiaaltype")).casefold() for p in profiles],
            }
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # studenten zonder beoordelingen
            self.student_means = np.nanmean(self.matrix, axis=1) if self.matrix.size else np.array([])

    def without_student(self, row: int) -> "Engine":
        """Kopie zonder referentiestudent `row` (voor leave-one-student-out evaluatie)."""
        e = copy.copy(self)
        e.matrix = np.delete(self.matrix, row, axis=0)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            e.student_means = np.nanmean(e.matrix, axis=1)
        total, count = np.nansum(e.matrix, axis=0), (~np.isnan(e.matrix)).sum(axis=0)
        prior, global_mean = self.settings["popularity_prior"], np.nanmean(e.matrix)
        e.popularity = (total + prior * global_mean) / (count + prior)
        if self.student_profiles is not None:
            e.student_profiles = {k: [v for i, v in enumerate(vals) if i != row]
                                  for k, vals in self.student_profiles.items()}
        return e

    @classmethod
    def load(cls, artifacts_dir, lemmatizer: Lemmatizer | None = None) -> "Engine":
        path = Path(artifacts_dir) / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(
                "Geen model gevonden op {}. Draai eerst: python build_artifacts.py".format(path)
            )
        bundle = joblib.load(path)  # alleen eigen artifacts laden (pickle)
        built_with = bundle["meta"].get("sklearn_version")
        if built_with and built_with != sklearn.__version__:
            warnings.warn(
                "Artifacts zijn gebouwd met scikit-learn {} maar hier draait {}. "
                "Bouw de artifacts opnieuw.".format(built_with, sklearn.__version__)
            )
        return cls(bundle, lemmatizer or Lemmatizer())

    # ------------------------------------------------------------------ invoer
    def _normalise_profile(self, profile: dict | None) -> dict:
        profile = profile or {}
        language = clean_preference(profile.get("voorkeur_taal")).casefold()
        limit = profile.get("max_leestijd_min")
        limit = None if limit is None or pd.isna(limit) else float(limit)
        return {
            "interesses": clean_preference(profile.get("interesses")),
            "voorkeur_genre": clean_preference(profile.get("voorkeur_genre")),
            "leesniveau": clean_preference(profile.get("leesniveau")),
            "voorkeur_materiaaltype": clean_preference(profile.get("voorkeur_materiaaltype")),
            "voorkeur_taal": LANGUAGE_ALIASES.get(language, language),
            "max_leestijd_min": limit,
        }

    def _read_history(self, history: list[dict] | None):
        """-> (intscore per bekende code, gezien-set, onbekende codes)."""
        if not history:
            return {}, set(), []
        frame = pd.DataFrame(history).reindex(columns=["cataloguscode", "beoordeling", "interactietype"])
        frame["cataloguscode"] = frame["cataloguscode"].astype(str)
        known = frame["cataloguscode"].isin(self.positions)
        unknown = sorted(set(frame.loc[~known, "cataloguscode"]))
        frame = frame.loc[known].copy()
        frame["intscore"] = interaction_scores(frame["interactietype"], frame["beoordeling"], self.settings).to_numpy()
        seen = set(frame["cataloguscode"])
        scores = frame.dropna(subset=["intscore"]).groupby("cataloguscode")["intscore"].mean().to_dict()
        return scores, seen, unknown

    # ------------------------------------------------------------------ filters
    def _filter_active(self, profile: dict, name: str) -> bool:
        if name == "niveau":
            return bool(profile["leesniveau"])
        if name == "taal":
            return bool(profile["voorkeur_taal"])
        return profile["max_leestijd_min"] is not None

    def _apply(self, idx: np.ndarray, profile: dict, active) -> np.ndarray:
        if "niveau" in active and profile["leesniveau"]:
            keep = np.array(
                [niveau_compatibel(profile["leesniveau"], self.item_levels[i]) for i in idx], dtype=bool
            )
            idx = idx[keep]
        if "taal" in active and profile["voorkeur_taal"]:
            idx = idx[self.item_languages[idx] == profile["voorkeur_taal"]]
        if "leestijd" in active and profile["max_leestijd_min"] is not None:
            times = self.reading_times[idx]
            idx = idx[np.isfinite(times) & (times <= profile["max_leestijd_min"])]
        return idx

    def _filtered_candidates(self, idx, profile, aantal, filters):
        """Harde filters; laat ze los (in vaste volgorde) als er te weinig overblijft."""
        if not filters:
            return idx, []
        stages = FILTER_STAGES if filters is True else [tuple(filters), ()]
        for stage in stages:
            kept = self._apply(idx, profile, stage)
            if len(kept) >= aantal or not stage:
                dropped = [
                    name for name in ALL_FILTERS if name not in stage and self._filter_active(profile, name)
                ]
                return kept, dropped
        return idx, []

    # ------------------------------------------------------------------ content-based
    def _content(self, profile: dict, positive_codes: list[str], idx: np.ndarray):
        """-> (profielvector, similarity, bonus) of None als er niets is om op te rangschikken."""
        parts = [profile["interesses"]]
        if self.settings["profile_uses_genre"]:
            parts.append(profile["voorkeur_genre"])
        clean_profile = self.preprocess(" ".join(part for part in parts if part))
        positive_idx = [self.positions[c] for c in positive_codes if c in self.positions]
        positive_text = " ".join(self.cb_text[positive_idx]) if positive_idx else ""
        text = " ".join([clean_profile] * self.settings["profile_weight"] + [positive_text]).strip()
        vector = self.vectorizer.transform([text])

        genre_pref = profile["voorkeur_genre"].casefold()
        type_pref = profile["voorkeur_materiaaltype"].casefold()
        bonus = np.zeros(len(idx), dtype=float)
        if genre_pref:
            bonus += self.settings["bonus_genre"] * (self.item_genres[idx] == genre_pref)
        if type_pref:
            bonus += self.settings["bonus_type"] * (self.item_types[idx] == type_pref)
        level_bonus = self.settings.get("bonus_niveau", 0.0)
        if level_bonus and profile["leesniveau"]:
            bonus += level_bonus * np.array(
                [niveau_compatibel(profile["leesniveau"], self.item_levels[i]) for i in idx], dtype=float
            )

        if vector.nnz:
            similarity = (self.item_vectors[idx] @ vector.T).toarray().ravel()
        elif genre_pref or type_pref or (profile["leesniveau"] and self.settings.get("bonus_niveau", 0.0)):
            similarity = np.zeros(len(idx), dtype=float)  # alleen voorkeuren (bonussen), geen tekst
        else:
            return None
        return vector, similarity, bonus

    def _top_terms(self, vector_a, vector_b, limit=3) -> list[str]:
        contribution = vector_a.multiply(vector_b).toarray().ravel()
        order = np.argsort(-contribution)[:limit]
        return [self.terms[i] for i in order if contribution[i] > 0]

    # ------------------------------------------------------------------ user-based CF
    def _cf_predict(self, user_scores: dict[str, float]) -> np.ndarray:
        """Voorspel scores voor alle boeken voor een NIEUWE gebruiker (fold-in).

        Zelfde rekenwerk als predict_user_based_scores in de notebook: Pearson op
        gezamenlijk beoordeelde boeken, shrinkage overlap/(overlap+10), alleen positieve
        buren, top-10, gemiddelde + gewogen afwijking van de buren, geclipt op 1-5.
        De matrix zelf wordt niet aangepast.
        """
        n_items = self.matrix.shape[1]
        prediction = np.full(n_items, np.nan)
        if len(user_scores) < 2 or self.matrix.shape[0] == 0:
            return prediction
        cf = self.settings["user_cf"]

        user = np.full(n_items, np.nan)
        for code, score in user_scores.items():
            user[self.positions[code]] = score
        user_mean = np.nanmean(user)

        matrix = self.matrix
        mask = ~np.isnan(matrix) & ~np.isnan(user)[None, :]
        overlap = mask.sum(axis=1).astype(float)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # rijen zonder overlap geven NaN
            u = np.where(mask, user[None, :], np.nan)
            m = np.where(mask, matrix, np.nan)
            du = np.where(mask, u - np.nanmean(u, axis=1, keepdims=True), 0.0)
            dm = np.where(mask, m - np.nanmean(m, axis=1, keepdims=True), 0.0)
            correlation = (du * dm).sum(axis=1) / np.sqrt((du**2).sum(axis=1) * (dm**2).sum(axis=1))
            similarity = correlation * overlap / (overlap + cf["similarity_shrinkage"])

        similarity = np.where(np.isfinite(similarity), similarity, 0.0)
        similarity = np.where(similarity > 0, similarity, 0.0) if cf["only_positive_neighbors"] else similarity
        order = np.argsort(-np.abs(similarity), kind="stable")[: cf["n_neighbors"]]
        order = order[similarity[order] != 0]
        if not len(order):
            return prediction

        weights = similarity[order]
        deviations = matrix[order] - self.student_means[order][:, None]
        rated = ~np.isnan(deviations)
        support = rated.sum(axis=0)
        numerator = np.where(rated, weights[:, None] * np.nan_to_num(deviations), 0.0).sum(axis=0)
        denominator = np.where(rated, np.abs(weights)[:, None], 0.0).sum(axis=0)
        eligible = (support >= cf["min_item_support"]) & (denominator > 0) & np.isnan(user)
        prediction[eligible] = np.clip(user_mean + numerator[eligible] / denominator[eligible], 1, 5)
        return prediction

    def _profile_cf_predict(self, profile: dict) -> np.ndarray:
        """CF-voorspellingen voor een gebruiker ZONDER bruikbare beoordelingen.

        De buren zijn de referentiestudenten met het meest vergelijkbare leesprofiel (niveau, interesses,
        genre, type). Daarna rekenen we als bij user-based CF: gemiddelde + gewogen afwijking van de buren.
        """
        cfg = self.settings.get("profile_cf") or {}
        n_items = self.matrix.shape[1]
        prediction = np.full(n_items, np.nan)
        if not cfg.get("enabled") or self.student_profiles is None or self.matrix.shape[0] == 0:
            return prediction
        sp, weights = self.student_profiles, cfg["weights"]
        n_students = self.matrix.shape[0]
        total, used = np.zeros(n_students), 0.0

        levels = niveau_tokens(profile["leesniveau"])
        if levels:
            total += weights["niveau"] * np.array(
                [len(levels & t) / len(levels | t) if t else 0.0 for t in sp["niveau"]])
            used += weights["niveau"]
        wanted = frozenset(p.strip().casefold() for p in re.split(r"[,;]", profile["interesses"]) if p.strip())
        if wanted:
            total += weights["interesses"] * np.array(
                [len(wanted & t) / len(wanted | t) if t else 0.0 for t in sp["interesses"]])
            used += weights["interesses"]
        for key, field in (("genre", "voorkeur_genre"), ("type", "voorkeur_materiaaltype")):
            wanted_value = profile[field].casefold()
            if wanted_value:
                total += weights[key] * np.array([float(v == wanted_value) for v in sp[key]])
                used += weights[key]
        if not used:
            return prediction

        similarity = total / used
        order = np.argsort(-similarity, kind="stable")[: cfg["n_neighbors"]]
        order = order[similarity[order] > 0]
        order = order[np.isfinite(self.student_means[order])]
        if not len(order):
            return prediction

        w = similarity[order]
        user_mean = float(np.sum(w * self.student_means[order]) / np.sum(w))
        deviations = self.matrix[order] - self.student_means[order][:, None]
        rated = ~np.isnan(deviations)
        numerator = np.where(rated, w[:, None] * np.nan_to_num(deviations), 0.0).sum(axis=0)
        denominator = np.where(rated, np.abs(w)[:, None], 0.0).sum(axis=0)
        eligible = denominator > 0
        prediction[eligible] = np.clip(user_mean + numerator[eligible] / denominator[eligible], 1, 5)
        return prediction

    # ------------------------------------------------------------------ boekgegevens
    def _book(self, i: int) -> dict:
        row = self.catalog.iloc[i]

        def value(column):
            return _py(row[column]) if column in self.catalog.columns else None

        authors = value("Auteur")
        estimated = bool(self.estimated_time[i]) if self.has_estimate_marker else None
        return {
            "cataloguscode": str(self.codes[i]),
            "titel": value("Titel"),
            "auteurs": [a.strip() for a in str(authors).split(";") if a.strip()] if authors else [],
            "omschrijving": value("Korte omschrijving"),
            "niveau": value("Niveau"),
            "type_materiaal": value("Type materiaal"),
            "genre": value("genre"),
            "taal": value("taal"),
            "geschatte_leestijd_min": value("geschatte_leestijd_min"),
            "leestijd_geschat": estimated,
        }

    def _explanation(self, i, vector, profile, has_history, cf_value) -> str:
        parts = []
        if vector is not None and vector.nnz:
            words = self._top_terms(self.item_vectors[i], vector)
            if words:
                source = "je interesses en leesgeschiedenis" if has_history else "je interesses"
                parts.append("sluit aan bij {}: {}".format(source, ", ".join(words)))
        if profile["voorkeur_genre"] and self.item_genres[i] == profile["voorkeur_genre"].casefold():
            parts.append("genre {} past bij je voorkeur".format(self.catalog.at[i, "genre"]))
        if profile["voorkeur_materiaaltype"] and self.item_types[i] == profile["voorkeur_materiaaltype"].casefold():
            parts.append("materiaaltype {} past bij je voorkeur".format(self.catalog.at[i, "Type materiaal"]))
        if profile["leesniveau"]:
            parts.append("het niveau ({}) past bij je leesniveau".format(self.catalog.at[i, "Niveau"]))
        if cf_value is not None and np.isfinite(cf_value) and cf_value >= 3.5:
            parts.append("lezers met een vergelijkbaar leesprofiel waarderen dit boek hoog")
        if self.has_estimate_marker and self.estimated_time[i]:
            parts.append("let op: de leestijd is een schatting")
        return "; ".join(parts) or "geen specifieke match gevonden"

    # ------------------------------------------------------------------ aanbevelingen
    def recommend(self, profile: dict | None, history: list[dict] | None, aantal: int = 3, filters: bool = True,
                  components: tuple = ("content", "cf")) -> dict:
        """`components` is alleen bedoeld voor evaluatie (ablaties); de API gebruikt altijd beide."""
        notes: list[str] = []
        profile = self._normalise_profile(profile)
        user_scores, seen, unknown = self._read_history(history)
        if unknown:
            notes.append("Genegeerd: {} onbekende cataloguscode(s) in de geschiedenis.".format(len(unknown)))

        idx = np.arange(len(self.codes))
        if seen:
            idx = idx[~np.isin(self.codes, list(seen))]
        if not len(idx):
            return {"model": None, "aanbevelingen": [], "opmerkingen": notes + ["Alle materialen zijn al gezien."]}

        idx, dropped = self._filtered_candidates(idx, profile, aantal, filters)
        if dropped:
            notes.append("Te weinig materialen voldeden aan alle filters; niet toegepast: {}.".format(", ".join(dropped)))
        if not len(idx):
            return {"model": None, "aanbevelingen": [], "opmerkingen": notes + ["Geen kandidaten over."]}

        positive = [c for c, s in user_scores.items() if s >= self.settings["positive_from"]]
        content = self._content(profile, positive, idx) if "content" in components else None
        cf_all = self._cf_predict(user_scores) if "cf" in components else np.full(self.matrix.shape[1], np.nan)
        cf = cf_all[idx]
        has_cf = bool(np.isfinite(cf).any())
        if "cf" in components and not has_cf:
            # geen (bruikbare) eigen beoordelingen: CF via lezers met een vergelijkbaar profiel
            cf = self._profile_cf_predict(profile)[idx]
            has_cf = bool(np.isfinite(cf).any())
            if has_cf:
                notes.append("Collaboratief deel gebaseerd op lezers met een vergelijkbaar leesprofiel "
                             "(eigen beoordelingen zijn nog niet genoeg om met andere lezers te vergelijken).")

        if content is None and not has_cf:
            pop = self.popularity[idx]
            order = np.argsort(-pop, kind="stable")[: max(0, aantal)]
            notes.append("Geen profiel of geschiedenis om op te baseren; getoond zijn de populairste boeken.")
            results = []
            for position in order:
                book = self._book(idx[position])
                book.update(score=round(float(minmax(pop)[position]), 4), content_score=None,
                            voorspelde_beoordeling=None, uitleg="populair bij andere studenten")
                results.append(book)
            return {"model": "populariteit", "aanbevelingen": results, "opmerkingen": notes}

        vector = similarity = bonus = None
        content_total = np.full(len(idx), np.nan)
        if content is not None:
            vector, similarity, bonus = content
            content_total = similarity + bonus

        w = self.settings["hybrid_content_weight"]
        if content is not None and has_cf:
            model, score = "hybrid", (1 - w) * minmax(cf) + w * minmax(content_total)
        elif content is not None:
            pop_weight = self.settings.get("cold_start_popularity_weight", 0.0)
            model = "content-based"
            score = (1 - pop_weight) * minmax(content_total) + pop_weight * minmax(self.popularity[idx])
            if history:
                notes.append("Geen bruikbare overlap met andere lezers; alleen content-based gebruikt.")
        else:
            model, score = "user-based CF", minmax(cf)
            score = np.where(np.isfinite(cf), score, -1.0)

        order = np.argsort(-score, kind="stable")[: max(0, aantal)]
        results = []
        for position in order:
            i = idx[position]
            book = self._book(i)
            cf_value = _py(float(cf[position])) if np.isfinite(cf[position]) else None
            book.update(
                score=round(float(score[position]), 4),
                content_score=round(float(content_total[position]), 4) if content is not None else None,
                voorspelde_beoordeling=round(cf_value, 2) if cf_value is not None else None,
                uitleg=self._explanation(i, vector, profile, bool(positive), cf_value),
            )
            results.append(book)
        return {"model": model, "aanbevelingen": results, "opmerkingen": notes}

    # ------------------------------------------------------------------ lijkt op
    def similar(self, code: str, aantal: int = 3, niveau: str | None = None, taal: str | None = None) -> dict:
        """Boeken die inhoudelijk lijken op `code` (cosine similarity op de TF-IDF-vectoren)."""
        code = str(code)
        if code not in self.positions:
            raise KeyError(code)
        source = self.positions[code]
        similarities = (self.item_vectors @ self.item_vectors[source].T).toarray().ravel()

        profile = self._normalise_profile({"leesniveau": niveau, "voorkeur_taal": taal})
        idx = np.arange(len(self.codes))
        idx = idx[idx != source]
        idx = self._apply(idx, profile, ("niveau", "taal"))
        order = idx[np.argsort(-similarities[idx], kind="stable")]
        order = [i for i in order if similarities[i] > 0][: max(0, aantal)]

        results = []
        for i in order:
            book = self._book(i)
            words = self._top_terms(self.item_vectors[i], self.item_vectors[source])
            book.update(
                score=round(float(similarities[i]), 4),
                uitleg="lijkt op '{}': gedeelde onderwerpen {}".format(
                    self.catalog.at[source, "Titel"], ", ".join(words) or "-"
                ),
            )
            results.append(book)
        return {"bron": self._book(source), "gelijkaardig": results}
