"""Letterlijk overgenomen uit de notebook (cel Collaboratief). Alleen als referentie in tests."""
import pandas as pd
import numpy as np
from itertools import combinations


def calculate_interaction_score(score_inputs, weights):
    """Bereken een gewogen score; ontbrekende signalen tellen niet mee."""
    weights = pd.Series(weights, dtype="float64")
    if weights.empty:
        raise ValueError("Geef minstens ??n scorekolom met een gewicht op.")
    if weights.index.has_duplicates:
        raise ValueError("Scorekolommen mogen niet dubbel voorkomen in weights.")
    if weights.isna().any() or not np.isfinite(weights.to_numpy()).all() or (weights <= 0).any():
        raise ValueError("Alle gewichten moeten eindig en groter dan nul zijn.")

    missing_columns = weights.index.difference(score_inputs.columns)
    if not missing_columns.empty:
        raise KeyError("Ontbrekende scorekolommen: {}".format(list(missing_columns)))

    values = score_inputs.loc[:, weights.index]
    weighted_sum = values.mul(weights, axis="columns").sum(axis=1, min_count=1)
    available_weight = values.notna().mul(weights, axis="columns").sum(axis=1)
    return weighted_sum.div(available_weight.where(available_weight > 0))


def aggregate_pair_scores(interactions, score_column="intscore"):
    """Gemiddelde score en bekende beoordeling per student-materiaalpaar."""
    required_columns = {"student_id", "cataloguscode", score_column}
    missing_columns = required_columns.difference(interactions.columns)
    if missing_columns:
        raise KeyError("Ontbrekende kolommen: {}".format(sorted(missing_columns)))

    scored = interactions.copy()
    aggregations = {score_column: "mean"}
    if "beoordeling" in scored.columns and score_column != "beoordeling":
        scored["beoordeling"] = pd.to_numeric(scored["beoordeling"], errors="coerce")
        aggregations["beoordeling"] = "mean"

    pairs = scored.groupby(
        ["student_id", "cataloguscode"], as_index=False
    ).agg(aggregations)
    return pairs.dropna(subset=[score_column]).reset_index(drop=True)


def calculate_confidence(similarities):
    """Geef een heuristische onderbouwing tussen 0 en 1, geen kans."""
    weights = similarities.abs().dropna()
    weights = weights[weights > 0]
    if weights.empty:
        return 0.0

    sum_weights = weights.sum()
    effective_neighbors = sum_weights ** 2 / weights.pow(2).sum()
    mean_similarity = weights.mean()
    return float(
        mean_similarity
        * effective_neighbors / (effective_neighbors + CONFIDENCE_PRIOR)
    )


def prediction_frame(predictions):
    columns = ["Voorspelde score", "Confidence (heuristisch, 0-1)"]
    if not predictions:
        return pd.DataFrame(columns=columns, dtype="float64")
    frame = pd.DataFrame.from_dict(
        predictions, orient="index", columns=columns
    ).astype("float64")
    frame.index.name = "cataloguscode"
    return frame


def select_neighbors(similarities, settings):
    neighbors = similarities.dropna()
    neighbors = neighbors[neighbors != 0]
    if settings["only_positive_neighbors"]:
        return neighbors[neighbors > 0].nlargest(settings["n_neighbors"])
    strongest = neighbors.abs().nlargest(settings["n_neighbors"])
    return neighbors.reindex(strongest.index)


def predict_item_based_scores(train_matrix, user_ids, settings=None):
    """Voorspel ongeziene items met item-item-similariteit en confidence."""
    settings = ITEM_SETTINGS if settings is None else settings
    user_means = train_matrix.mean(axis=1)
    centered = train_matrix.sub(user_means, axis="index")
    observed = train_matrix.notna().astype("int64")
    overlap = observed.T @ observed
    similarities = centered.corr(min_periods=settings["min_common_students"])
    similarities = similarities.mul(
        overlap.div(overlap + settings["similarity_shrinkage"])
    )
    item_support = observed.sum(axis=0)
    predictions_by_user = {}

    for user_id in user_ids:
        if user_id not in train_matrix.index:
            predictions_by_user[user_id] = prediction_frame({})
            continue
        history = train_matrix.loc[user_id].dropna()
        if history.empty:
            predictions_by_user[user_id] = prediction_frame({})
            continue

        centered_history = centered.loc[user_id].reindex(history.index)
        candidates = train_matrix.loc[user_id].isna() & (item_support >= settings["min_item_support"])
        predictions = {}
        for candidate_id in train_matrix.columns[candidates]:
            neighbors = select_neighbors(
                similarities.loc[candidate_id].reindex(history.index), settings
            )
            weight_total = neighbors.abs().sum()
            if neighbors.empty or weight_total == 0:
                continue
            deviations = centered_history.reindex(neighbors.index)
            score = user_means.loc[user_id] + (neighbors * deviations).sum() / weight_total
            predictions[candidate_id] = (
                score,
                calculate_confidence(neighbors),
            )

        frame = prediction_frame(predictions)
        frame["Voorspelde score"] = frame["Voorspelde score"].clip(1, 5)
        predictions_by_user[user_id] = frame
    return predictions_by_user


def predict_user_based_scores(train_matrix, user_ids, settings=None):
    """Voorspel ongeziene items met user-user-similariteit en confidence."""
    settings = USER_SETTINGS if settings is None else settings
    user_means = train_matrix.mean(axis=1)
    centered = train_matrix.sub(user_means, axis="index")
    observed = train_matrix.notna().astype("int64")
    overlap = observed @ observed.T
    similarities = centered.T.corr(min_periods=settings["min_common_items"])
    similarities = similarities.mul(
        overlap.div(overlap + settings["similarity_shrinkage"])
    )
    predictions_by_user = {}

    for user_id in user_ids:
        if user_id not in train_matrix.index:
            predictions_by_user[user_id] = prediction_frame({})
            continue
        neighbors = select_neighbors(similarities.loc[user_id].drop(index=user_id), settings)
        if neighbors.empty:
            predictions_by_user[user_id] = prediction_frame({})
            continue

        neighbor_deviations = centered.loc[neighbors.index]
        support = neighbor_deviations.notna().sum(axis=0)
        candidates = train_matrix.loc[user_id].isna() & (support >= settings["min_item_support"])
        predictions = {}
        for candidate_id in train_matrix.columns[candidates]:
            item_deviations = neighbor_deviations[candidate_id].dropna()
            item_neighbors = neighbors.reindex(item_deviations.index).dropna()
            if item_neighbors.empty:
                continue
            weight_total = item_neighbors.abs().sum()
            if weight_total == 0:
                continue
            score = user_means.loc[user_id] + (
                item_neighbors * item_deviations.reindex(item_neighbors.index)
            ).sum() / weight_total
            predictions[candidate_id] = (
                score,
                calculate_confidence(item_neighbors),
            )

        frame = prediction_frame(predictions)
        frame["Voorspelde score"] = frame["Voorspelde score"].clip(1, 5)
        predictions_by_user[user_id] = frame
    return predictions_by_user


TOP_K = 3
CONFIDENCE_PRIOR = 3
USER_SETTINGS = {
    'n_neighbors': 10,
    'min_common_items': 1,
    'min_item_support': 1,
    'similarity_shrinkage': 10,
    'only_positive_neighbors': True,
}
