# Leesmateriaal recommender – REST API

Hybride recommender (user-based collaborative filtering + content-based) uit de notebook,
als REST API voor de webapplicatie. Geeft de top 3 (of een ander aantal) aanbevolen boeken
terug en kan boeken vinden die lijken op een ander boek.

## Vereisten

Dit moet op je computer staan om het project te kunnen draaien:

| Vereiste | Waarvoor | Downloaden |
|---|---|---|
| **Anaconda** (of Miniconda) | Maakt de omgeving met Python 3.12 en beheert die. Het project draait alleen via conda. | [Anaconda](https://www.anaconda.com/download) · [Miniconda](https://docs.conda.io/en/latest/miniconda.html) |
| **De drie CSV's uit de notebook** | Data om het model mee te bouwen: `cleaned_Leesmateriaal.csv`, `cleaned_Interacties.csv`, `cleaned_Student.csv` | Zelf aanmaken met de notebook, daarna in `data/` zetten |
| **Internet** (alleen bij de eerste installatie) | Pakketten uit `requirements.txt`, het Nederlandse taalmodel (ca. 570 MB, [spaCy `nl_core_news_lg`](https://spacy.io/models/nl)) en de [NLTK-stopwoorden](https://www.nltk.org/data.html) | n.v.t. |
| **Een code-editor** (optioneel) | Om de code te bekijken of aan te passen | [VS Code](https://code.visualstudio.com/download) |

Python zelf hoef je niet apart te installeren: dat doet conda in de eerste stap hieronder. De Python-pakketten staan in
`requirements.txt`; Anaconda zelf staat daar niet in, omdat dat een programma is dat je eerst installeert en geen pakket.

De commando's hieronder zijn voor een terminal op macOS of Linux. Op Windows gebruik je de *Anaconda Prompt* en
`copy` in plaats van `cp`.

## Installeren (eenmalig)

```bash
# 1. Conda-omgeving met Python 3.12 maken en activeren
conda create -n recommender python=3.12 -y
conda activate recommender              # je prompt begint nu met (recommender)
python --version                        # moet 3.12.x zijn

# 2. Naar de projectmap, afhankelijkheden en Nederlands taalmodel installeren
cd recommender-api
python -m pip install -r requirements.txt
python -m spacy download nl_core_news_lg

# 3. Zet de datasets in /data

# 4. Het model bouwen (ca. 20 seconden; opnieuw doen bij nieuwe data of gewijzigde instellingen)
python build_artifacts.py --data-dir data --out artifacts
```

## Starten (elke keer)

```bash
conda activate recommender
cd recommender-api
python -m uvicorn app.main:app --port 8000
```

Gebruik altijd `python -m uvicorn` en `python -m pip` (en niet los `uvicorn` of `pip`): dan weet je zeker dat ze
bij de Python van deze conda-omgeving horen.

Controleren, in een tweede terminal:

```bash
curl localhost:8000/health
curl -X POST localhost:8000/recommendations -H "Content-Type: application/json" \
     -d '{"profiel": {"interesses": "liefde, relaties", "leesniveau": "3F"}}'
```

Of open de interactieve documentatie (Swagger) op http://localhost:8000/docs en probeer de endpoints daar uit.

Stoppen: `Ctrl+C`. Met `--reload` achter het uvicorn-commando herstart de API automatisch bij codewijzigingen.
In VS Code kies je via Cmd+Shift+P → "Python: Select Interpreter" de omgeving `recommender` en open je daarna een
nieuwe terminal.

### Instellingen en API-sleutel

| Variabele | Betekenis |
|---|---|
| `ARTIFACTS_DIR` | map met `model.joblib` (standaard `artifacts`) |
| `API_KEY` | indien gezet moet elk verzoek behalve `/health` en `/docs` de header `X-API-Key` meesturen |
| `CORS_ORIGINS` | kommagescheiden origins, alleen nodig als een browser de API direct aanroept |

Zonder `API_KEY` is de API open. Zet de sleutel in een `.env`-bestand, dan hoef je hem niet elke keer in te typen:

```bash
cp .env.example .env                    # pas daarna API_KEY in .env aan
python -m uvicorn app.main:app --port 8000 --env-file .env
```

Stuur daarna `-H "X-API-Key: <je sleutel>"` mee. `.env` staat in `.gitignore`; zet de sleutel nooit in git. De sleutel hoort
alleen in de backend, nooit in de front-end.

### Veelvoorkomende meldingen

| Melding | Oplossing |
|---|---|
| `conda: command not found` | Anaconda is niet geïnstalleerd, of de terminal is nog niet opnieuw geopend. Draai `conda init zsh` en open een nieuwe terminal |
| `EnvironmentNameNotFound` / `Could not find conda environment: recommender` | De eenmalige installatie is nog niet gedaan: begin bij stap 1 van "Installeren" |
| `ModuleNotFoundError: No module named 'fastapi'` | De omgeving is niet actief (prompt moet beginnen met `(recommender)`), of de pakketten staan ergens anders. Doe `conda activate recommender` en dan `python -m pip install -r requirements.txt` |
| `zsh: command not found: uvicorn` | Start met `python -m uvicorn app.main:app --port 8000` binnen de actieve omgeving |
| Een traceback met `/opt/anaconda3/bin/uvicorn` en een andere Python-versie dan 3.12 | Je gebruikt de `uvicorn` van Anaconda base. Activeer `recommender` en start met `python -m uvicorn ...` |
| `OSError: [E050] Can't find model 'nl_core_news_lg'` | `python -m spacy download nl_core_news_lg` draaien, binnen de actieve omgeving |
| `Geen model gevonden op artifacts/model.joblib` | Eerst stap 4 van "Installeren" (`build_artifacts.py`) draaien |
| `address already in use` | Een ander programma gebruikt poort 8000: start met `--port 8001` |
| Waarschuwing over andere scikit-learn-versie | Bouw de artifacts opnieuw met `build_artifacts.py`, in dezelfde omgeving |

Helemaal opnieuw beginnen: `conda deactivate && conda env remove -n recommender` en dan opnieuw "Installeren".

## Plek in de totale flow

De webapp praat nooit rechtstreeks met deze API: de NestJS-backend doet dat, zodat de API-sleutel verborgen blijft
en de backend het profiel en de leeslijst van de student al kent.

```
Student (Vue)               NestJS-backend                         Recommender-API (Python)
     |                            |                                          |
     | 1. leesprofiel invullen    |                                          |
     |--------------------------->| profiel opslaan                          |
     | 2. boeken lezen/beoordelen |                                          |
     |--------------------------->| leeslijst opslaan                        |
     | 3. adviespagina openen     |                                          |
     |--------------------------->| profiel + leeslijst ophalen              |
     |                            | geen leesprofiel? -> melding "vul eerst  |
     |<---------------------------|   je leesprofiel in", GEEN API-aanroep   |
     |                            | omzetten naar het request                |
     |                            |-- POST /recommendations ---------------->| top 3 bepalen (hybride)
     |                            |<-- 3x cataloguscode, score, uitleg ------|
     |                            | codes terugvertalen naar eigen boeken    |
     |<---------------------------| 3 boeken + uitleg                        |
     | 4. boekdetail openen       |                                          |
     |--------------------------->|-- GET /books/{code}/similar ------------>|
     |<---------------------------|<-- 3 vergelijkbare boeken ---------------|
```

De vertaling in stap 3 (backend → request):

| Webapp | Request |
|---|---|
| gekozen thema's (en gewenste gevoel) | `profiel.interesses` (kommagescheiden) |
| leesniveau | `profiel.leesniveau` |
| "waargebeurd of fictie" | `profiel.voorkeur_genre` (`informatief` of `fictie`) |
| boek in leeslijst, niet gelezen | `geschiedenis`: `interactietype = opgeslagen` |
| boek gelezen met beoordeling | `geschiedenis`: `interactietype = gelezen` + `beoordeling` |

## Contract met de webapp

De API is **stateless**: de webapp stuurt het profiel en de leesgeschiedenis van de gebruiker
mee. De studenten uit de trainingsdataset worden alleen gebruikt als referentiepopulatie
("lezers die lijken op jou"); er wordt niets opgeslagen.

### `POST /recommendations`  (acceptatiecriterium 1)

```json
{
  "aantal": 3,
  "profiel": {
    "interesses": "technologie, humor, sport",
    "voorkeur_genre": "informatief",
    "leesniveau": "3F",
    "voorkeur_materiaaltype": "boek",
    "voorkeur_taal": "NL",
    "max_leestijd_min": 300
  },
  "geschiedenis": [
    { "cataloguscode": "CAT-00223", "beoordeling": 4, "interactietype": "opgeslagen" },
    { "cataloguscode": "CAT-00266", "beoordeling": 5, "interactietype": "gelezen" }
  ],
  "filters": false
}
```

Alles is optioneel. `interactietype` is een van `geliket`, `opgeslagen`, `gelezen`, `bekeken`,
`niet_afgemaakt`, `afgewezen`; `beoordeling` is 1–5. Antwoord:

```json
{
  "model": "hybrid",
  "aanbevelingen": [
    {
      "cataloguscode": "CAT-00041", "titel": "…", "auteurs": ["…"], "omschrijving": "…",
      "niveau": "3F", "type_materiaal": "boek", "genre": "informatief", "taal": "NL",
      "geschatte_leestijd_min": 240.0, "leestijd_geschat": false,
      "score": 0.91, "content_score": 0.42, "voorspelde_beoordeling": 4.3,
      "uitleg": "sluit aan bij je interesses en leesgeschiedenis: sport, techniek; …"
    }
  ],
  "opmerkingen": []
}
```

`model` laat zien wat er gebruikt is:

| `model` | wanneer |
|---|---|
| `hybrid` | de normale situatie: 50% content-based, 50% collaboratief. Heeft de gebruiker bruikbare beoordelingen, dan rekent de CF-helft daarmee; zo niet, dan met lezers met een vergelijkbaar leesprofiel (staat in `opmerkingen`; ook als er wel beoordelingen zijn maar te weinig overlap met andere lezers) |
| `content-based` | alleen als er geen studentprofielen in de artifacts zitten (build zonder `cleaned_Student.csv`) |
| `user-based CF` | alleen geschiedenis, geen bruikbaar profiel |
| `populariteit` | profiel zonder herkenbare interesses of voorkeuren (bijv. alleen onbekende woorden); populairste boeken |

**Zonder leesprofiel geen advies.** De webapp-backend hoort dit eerst af te vangen en de student naar de
leesprofiel-pagina te sturen, zonder de API aan te roepen. Als het toch fout gaat, weigert de API zelf:

```json
HTTP 422
{ "detail": { "code": "LEESPROFIEL_ONTBREEKT",
              "bericht": "Er is geen bruikbaar leesprofiel meegestuurd. Laat de gebruiker eerst een leesprofiel invullen." } }
```

Bruikbaar = minstens één van `interesses`, `voorkeur_genre`, `leesniveau` of `voorkeur_materiaaltype` is ingevuld
(lege waarden, `geen voorkeur` en `gemengd` tellen niet). Taal en leestijd alleen is geen profiel, en geschiedenis
zonder profiel ook niet. Ongeldige invoer geeft ook 422, maar dan met `detail` als lijst; controleer `detail.code`.

`score` is een relatieve sorteerscore (0–1), geen kans. Boeken uit `geschiedenis` worden nooit
opnieuw aanbevolen. Onbekende `cataloguscode`s worden genegeerd en staan in `opmerkingen`.

### `GET /books/{cataloguscode}/similar?aantal=3`  (acceptatiecriterium 2)

Boeken die inhoudelijk lijken op een bepaald boek (cosine similarity op de TF-IDF-tekst, met
gedeelde termen als uitleg). Optioneel `niveau=3F` en `taal=NL`. Onbekende code geeft 404.

### `GET /health`

Status, aantal boeken en aantal referentiestudenten.

```bash
curl -X POST localhost:8000/recommendations -H "Content-Type: application/json" \
     -d '{"profiel": {"interesses": "voetbal, techniek"}}'
curl "localhost:8000/books/CAT-00223/similar?aantal=3"
```

## Hoe het werkt

- **Instellingen** staan in `app/config.py`: tekstvariant `zonder_genre` (omschrijving + trefwoorden, uit de notebook),
  zachte bonussen voor niveau (0,3), genre en type (0,15) en hybride-mix 50% content / 50% CF.
  De notebook gebruikte 75/25 en bonus 0,05; de keuzes staan onderbouwd in `EVALUATIE.md`.
- **Content-based**: TF-IDF + cosine similarity tussen het profiel (interesses, dubbel gewogen,
  plus de tekst van positief beoordeelde boeken) en elk boek, met zachte bonus voor genre en type.
- **User-based CF**: de geschiedenis van de gebruiker wordt als extra rij naast de
  student-itemmatrix gelegd. De rekenstappen zijn gelijk aan `predict_user_based_scores`
  (Pearson, shrinkage, alleen positieve buren, top 10). `tests/` vergelijkt dit numeriek met de
  letterlijke notebookfunctie.
- **CF op profielgelijkenis**: een gebruiker zonder (bruikbare) beoordelingen heeft niets om mee te correleren. Dan zijn
  de buren de 10 referentiestudenten met het meest vergelijkbare profiel (niveau, interesses, genre, type uit
  `cleaned_Student.csv`), en rekent de CF-helft verder als hierboven. Zo is het antwoord altijd het volledige hybride
  model. Bij ongeveer 5 beoordeelde boeken neemt de rating-CF het over (bij 3 boeken lukt dat voor ca. 60% van de gebruikers).
  Geef je steeds dezelfde beoordeling, dan is correlatie niet te berekenen en blijft het profiel-CF gelden.
- **Hybride**: beide scores per gebruiker naar 0–1 geschaald en gemengd, zoals in de notebook.
- **Harde filters** (niveau, taal, leestijd) staan standaard uit; niveau, genre en type werken als zachte bonus.
  Met `"filters": true` worden ze wel toegepast. Blijven er dan te weinig boeken over, dan worden ze in de volgorde
  leestijd → taal → niveau losgelaten; dat staat in `opmerkingen`.

## Aandachtspunten

- **Catalogus**: de API kent alleen de boeken uit `cleaned_Leesmateriaal.csv`. De webapp moet
  dezelfde `cataloguscode`s gebruiken. Nieuwe boeken: catalogus aanvullen en het model opnieuw bouwen.
- **Leren van echte gebruikers** gebeurt niet automatisch. Het model verbetert pas als je het
  opnieuw bouwt met geëxporteerde webapp-interacties (zelfde kolommen als `cleaned_Interacties.csv`).
- **`max_leestijd_min`** werkt als harde grens op `geschatte_leestijd_min`. In de echte data (studenten
  15–120 min, boeken mediaan 418 min) laat dit vrijwel alleen artikelen over; stuur het veld niet mee
  tenzij het echt een tijd per leessessie is (zie `EVALUATIE.md`).
- **Instellingen wijzigen** in `app/config.py` vraagt opnieuw bouwen (`python build_artifacts.py`).
- Het model is getraind op **alle** interacties. De evaluatiecijfers uit de notebook (getrainde
  split) zijn dus niet 1-op-1 van toepassing op deze API.
- Artifacts zijn pickles: laad alleen artifacts die je zelf gebouwd hebt, met dezelfde
  scikit-learn-versie (de API waarschuwt bij een verschil).

## Evaluatie

```bash
python scripts/evaluate.py --data-dir data --artifacts artifacts --seeds 5
```

Meet de API-route (profiel + geschiedenis) met leave-one-student-out, inclusief baselines.
Uitkomsten en interpretatie staan in `EVALUATIE.md`.

## Tests

```bash
python -m pip install -r requirements-dev.txt   # in de actieve conda-omgeving
python -m pytest
```

De tests gebruiken kleine synthetische data en hebben het spaCy-model niet nodig.
