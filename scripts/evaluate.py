"""Evaluatie van de recommender via dezelfde route als de API (profiel + geschiedenis in het request).

    python build_artifacts.py --data-dir data --out artifacts
    python scripts/evaluate.py --data-dir data --artifacts artifacts --seeds 5

Protocol (leave-one-student-out, zodat de student zelf niet in de referentiematrix zit):
  1. Per student 20% van de beoordeelde interacties achterhouden (de rest is `geschiedenis`).
  2. Profiel uit cleaned_Student.csv meesturen zoals de webapp dat zou doen.
  3. Relevant = achtergehouden beoordeling >= 4, K = 3 (zoals in de notebook).
Metrics gelijk aan de notebook:
  Candidate  = rangschik alleen de achtergehouden items (makkelijke taak, vergelijk met baselines!)
  Full-catalog = hoeveel achtergehouden relevante items staan in de top 3 van de héle catalogus
                 (zeer streng: alleen geobserveerde interacties tellen als treffer)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.recommender import Engine  # noqa: E402

K = 3
RELEVANCE = 4.0


def dcg(ranked, relevant, k):
    return sum(1 / np.log2(r + 1) for r, item in enumerate(ranked[:k], 1) if item in relevant)


def ndcg(ranked, relevant, k):
    ideal = min(k, len(relevant))
    return dcg(ranked, relevant, k) / sum(1 / np.log2(r + 1) for r in range(1, ideal + 1))


def engine_without(engine: Engine, row: int) -> Engine:
    return engine.without_student(row)


def profile_of(row: pd.Series) -> dict:
    return {
        "interesses": row.get("interesses"),
        "voorkeur_genre": row.get("voorkeur_genre"),
        "leesniveau": row.get("leesniveau"),
        "voorkeur_materiaaltype": row.get("voorkeur_materiaaltype"),
        "voorkeur_taal": row.get("voorkeur_taal"),
        "max_leestijd_min": row.get("max_leestijd_min"),
    }


def records(frame: pd.DataFrame) -> list[dict]:
    return [
        {"cataloguscode": r.cataloguscode,
         "beoordeling": None if pd.isna(r.beoordeling) else float(r.beoordeling),
         "interactietype": r.interactietype}
        for r in frame.itertuples()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    data = Path(args.data_dir)
    students = pd.read_csv(data / "cleaned_Student.csv").set_index("student_id")
    inter = pd.read_csv(data / "cleaned_Interacties.csv")
    engine = Engine.load(args.artifacts)
    row_of = {sid: i for i, sid in enumerate(sorted(inter["student_id"].astype(str).unique()))}
    n_items = len(engine.codes)

    # modellen: naam -> (gebruik geschiedenis?, gebruik profiel?, components, filters)
    configs = {
        "random":                    None,
        "populariteit":              (True, False, (), False),
        "content: alleen profiel":   (False, True, ("content",), False),
        "content: profiel+historie": (True, True, ("content",), False),
        "user-based CF":             (True, False, ("cf",), False),
        "HYBRIDE: alleen profiel":   (False, True, ("content", "cf"), False),
    "HYBRIDE (API-standaard)":   (True, True, ("content", "cf"), False),
    }
    filter_cfg = {"hybride + filters (aantal=3)": (True, True, ("content", "cf"), True)}

    acc = {name: {"cp": [], "cn": [], "fp": [], "fn": [], "h10": []} for name in [*configs, *filter_cfg]}
    labels, top3_all, latencies, relaxed, articles_in_top3 = [], [], [], 0, 0
    n_filter_requests = 0
    is_article = engine.item_types != "boek"

    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        for sid, student in students.iterrows():
            rows = inter[inter["student_id"].astype(str) == str(sid)]
            rated = rows[rows["beoordeling"].notna()]
            if len(rated) < 5:
                continue
            hold = rated.sample(frac=0.2, random_state=int(rng.integers(1 << 31)))
            train = rows.drop(hold.index)
            relevant = set(hold.loc[hold["beoordeling"] >= RELEVANCE, "cataloguscode"].astype(str))
            if not relevant:
                continue
            candidates = list(hold["cataloguscode"].astype(str).drop_duplicates())
            eng = engine_without(engine, row_of[str(sid)])
            history, profile = records(train), profile_of(student)

            def rank_for(cfg):
                use_hist, use_prof, comps, filters = cfg
                t = time.perf_counter()
                out = eng.recommend(profile if use_prof else {}, history if use_hist else [],
                                    aantal=n_items, filters=filters, components=comps)
                latencies.append(time.perf_counter() - t)
                return out

            for name, cfg in {**configs, **filter_cfg}.items():
                if name == "random":
                    seen = set(train["cataloguscode"].astype(str))
                    pool = [c for c in engine.codes if c not in seen]
                    full = list(rng.permutation(pool))
                    model = "random"
                elif name in filter_cfg:
                    out = eng.recommend(profile, history, aantal=K, filters=True)
                    full = [a["cataloguscode"] for a in out["aanbevelingen"]]
                    model = out["model"]
                    n_filter_requests += 1
                    relaxed += any("niet toegepast" in n for n in out["opmerkingen"])
                    articles_in_top3 += sum(is_article[eng.positions[c]] for c in full)
                else:
                    out = rank_for(cfg)
                    full = [a["cataloguscode"] for a in out["aanbevelingen"]]
                    model = out["model"]
                if name.startswith("HYBRIDE"):
                    labels.append(model)
                    top3_all.extend(full[:K])
                cand_rank = [c for c in full if c in set(candidates)] if name != "random" else \
                    list(rng.permutation(candidates))
                a = acc[name]
                a["fp"].append(sum(c in relevant for c in full[:K]) / K)
                a["fn"].append(ndcg(full[:K], relevant, K))
                a["h10"].append(float(any(c in relevant for c in full[:10])))
                if name not in filter_cfg:
                    a["cp"].append(sum(c in relevant for c in cand_rank[:K]) / K)
                    a["cn"].append(ndcg(cand_rank[:K], relevant, K))

    def m(values):
        return float(np.mean(values)) if values else float("nan")

    table = pd.DataFrame(
        {name: {"Candidate P@3": m(a["cp"]), "Candidate NDCG@3": m(a["cn"]),
                "Full-catalog P@3": m(a["fp"]), "Full-catalog NDCG@3": m(a["fn"]),
                "Hit@10 (volledige catalogus)": m(a["h10"]), "n gebruikers-rondes": len(a["fp"])}
         for name, a in acc.items()}
    ).T
    pd.set_option("display.width", 200)
    print("\nRESULTATEN (gemiddeld over {} seeds, leave-one-student-out)\n".format(args.seeds))
    print(table.round(3).to_string())
    print("\nGebruikt model bij HYBRIDE-requests:", pd.Series(labels).value_counts().to_dict())
    uniq = pd.Series(top3_all).value_counts()
    print("Diversiteit hybride top-3: {} unieke boeken van {}; meest aanbevolen boek komt in {:.0%} van de lijsten voor".format(
        len(uniq), n_items, uniq.iloc[0] / max(1, len(top3_all) / K)))
    print("Filters aan: leestijd/taal/niveau losgelaten in {:.0%} van de requests; {:.0%} van de aanbevolen items is geen boek".format(
        relaxed / max(1, n_filter_requests), articles_in_top3 / max(1, n_filter_requests * K)))
    print("Latency per recommend()-aanroep (volledige ranking van {} boeken): mediaan {:.1f} ms, p95 {:.1f} ms".format(
        n_items, 1000 * np.median(latencies), 1000 * np.percentile(latencies, 95)))


if __name__ == "__main__":
    main()
