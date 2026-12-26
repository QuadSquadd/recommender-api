"""REST API voor de leesmateriaal-recommender.

Starten:  python -m uvicorn app.main:app --port 8000
Docs:     http://localhost:8000/docs

Omgevingsvariabelen:
  ARTIFACTS_DIR   map met model.joblib            (standaard: artifacts)
  API_KEY         indien gezet moet elk verzoek (behalve /health) de header X-API-Key meesturen
  CORS_ORIGINS    kommagescheiden origins voor directe browseraanroepen (standaard: geen)
"""
from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from .recommender import Engine, has_usable_profile
from .schemas import AanbevelingRequest, AanbevelingResponse, GelijkaardigResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eén keer laden bij het opstarten; een request is daarna alleen nog matrixrekenen.
    app.state.engine = Engine.load(os.getenv("ARTIFACTS_DIR", "artifacts"))
    yield


app = FastAPI(
    title="Leesmateriaal recommender",
    description="Hybride aanbevelingen (user-based CF + content-based) voor leesmateriaal.",
    version="1.0.0",
    lifespan=lifespan,
)

if os.getenv("CORS_ORIGINS"):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.environ["CORS_ORIGINS"].split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Ongeldige of ontbrekende API-sleutel.")


def get_engine(request: Request) -> Engine:
    return request.app.state.engine


@app.get("/health", tags=["status"])
def health(engine: Engine = Depends(get_engine)):
    return {
        "status": "ok",
        "boeken": int(len(engine.codes)),
        "referentiestudenten": int(engine.matrix.shape[0]),
        "gebouwd_op": engine.meta.get("built_at"),
    }


@app.post(
    "/recommendations",
    response_model=AanbevelingResponse,
    tags=["aanbevelingen"],
    dependencies=[Depends(require_api_key)],
    summary="Top-N aanbevelingen voor een gebruiker (profiel + geschiedenis in het request)",
    responses={422: {"description": "Geen bruikbaar leesprofiel (`detail.code` = `LEESPROFIEL_ONTBREEKT`) of ongeldige invoer."}},
)
def recommendations(body: AanbevelingRequest, engine: Engine = Depends(get_engine)):
    # Vangnet: de webapp-backend hoort dit al af te vangen, maar zonder leesprofiel geven we geen advies.
    if not has_usable_profile(body.profiel.model_dump()):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "LEESPROFIEL_ONTBREEKT",
                "bericht": "Er is geen bruikbaar leesprofiel meegestuurd. Laat de gebruiker eerst een leesprofiel invullen.",
            },
        )
    return engine.recommend(
        body.profiel.model_dump(),
        [item.model_dump() for item in body.geschiedenis],
        aantal=body.aantal,
        filters=body.filters,
    )


@app.get(
    "/books/{cataloguscode}/similar",
    response_model=GelijkaardigResponse,
    tags=["aanbevelingen"],
    dependencies=[Depends(require_api_key)],
    summary="Boeken die lijken op een bepaald boek",
)
def similar_books(
    cataloguscode: str,
    aantal: int = Query(3, ge=1, le=20),
    niveau: str | None = Query(None, description="Optioneel niveaufilter, bv. 3F"),
    taal: str | None = Query(None, description="Optioneel taalfilter, bv. NL"),
    engine: Engine = Depends(get_engine),
):
    try:
        return engine.similar(cataloguscode, aantal=aantal, niveau=niveau, taal=taal)
    except KeyError:
        raise HTTPException(status_code=404, detail="Onbekende cataloguscode: {}".format(cataloguscode))
