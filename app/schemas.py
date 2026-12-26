from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Interactietype = Literal["geliket", "opgeslagen", "gelezen", "bekeken", "niet_afgemaakt", "afgewezen"]


class Profiel(BaseModel):
    """Leesprofiel van de gebruiker, zoals de webapp dat bijhoudt. Alles is optioneel."""

    interesses: str = Field("", description="Vrije tekst, bv. 'voetbal, true crime, techniek'")
    voorkeur_genre: str | None = Field(None, description="bv. 'fictie', 'informatief', 'poëzie'")
    leesniveau: str | None = Field(None, description="bv. '2F', '3F'. Wordt als filter gebruikt.")
    voorkeur_materiaaltype: str | None = Field(None, description="bv. 'boek', 'online artikel'")
    voorkeur_taal: str | None = Field(None, description="'NL' of 'EN' (ook 'Nederlands'/'Engels')")
    max_leestijd_min: float | None = Field(None, gt=0, description="Maximale leestijd in minuten")


class Interactie(BaseModel):
    """Eén interactie van de gebruiker met een boek uit de catalogus."""

    cataloguscode: str
    beoordeling: float | None = Field(None, ge=1, le=5)
    interactietype: Interactietype | None = None


class AanbevelingRequest(BaseModel):
    aantal: int = Field(3, ge=1, le=20)
    profiel: Profiel = Field(default_factory=Profiel)
    geschiedenis: list[Interactie] = Field(default_factory=list)
    filters: bool = Field(False, description="Harde filters op niveau, taal en leestijd. Standaard uit: niveau werkt als zachte bonus.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "aantal": 3,
                "profiel": {
                    "interesses": "technologie, humor, sport",
                    "voorkeur_genre": "informatief",
                    "leesniveau": "3F",
                    "voorkeur_taal": "NL",
                },
                "geschiedenis": [
                    {"cataloguscode": "CAT-00223", "beoordeling": 4, "interactietype": "opgeslagen"},
                    {"cataloguscode": "CAT-00266", "beoordeling": 5, "interactietype": "gelezen"},
                ],
            }
        }
    }


class Boek(BaseModel):
    cataloguscode: str
    titel: str | None = None
    auteurs: list[str] = []
    omschrijving: str | None = None
    niveau: str | None = None
    type_materiaal: str | None = None
    genre: str | None = None
    taal: str | None = None
    geschatte_leestijd_min: float | None = None
    leestijd_geschat: bool | None = None


class Aanbeveling(Boek):
    score: float = Field(description="Relatieve sorteerscore 0-1 (geen kans)")
    content_score: float | None = None
    voorspelde_beoordeling: float | None = Field(None, description="CF-voorspelling op schaal 1-5")
    uitleg: str


class AanbevelingResponse(BaseModel):
    model: Literal["hybrid", "content-based", "user-based CF", "populariteit"] | None
    aanbevelingen: list[Aanbeveling]
    opmerkingen: list[str] = []


class Gelijkaardig(Boek):
    score: float = Field(description="Cosine similarity 0-1")
    uitleg: str


class GelijkaardigResponse(BaseModel):
    bron: Boek
    gelijkaardig: list[Gelijkaardig]
