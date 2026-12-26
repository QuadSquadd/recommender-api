# Evaluatie van de API-route met de echte datasets

Uitgevoerd met `scripts/evaluate.py` op `cleaned_Leesmateriaal.csv` (283 boeken),
`cleaned_Interacties.csv` (2000 interacties) en `cleaned_Student.csv` (100 studenten), met het echte
spaCy-model `nl_core_news_lg`.

**Protocol.** Leave-one-student-out: de geteste student zit niet in de referentiematrix. 20% van de
beoordeelde interacties wordt achtergehouden, de rest gaat als `geschiedenis` mee, het profiel uit
`cleaned_Student.csv` als `profiel`. Relevant = beoordeling >= 4, K = 3, metrics gelijk aan de notebook.
5 seeds, 372 student-rondes met minstens één relevant achtergehouden item. De splitsing wijkt af van
die van de notebook, dus de getallen zijn vergelijkbaar in orde van grootte, niet identiek.

## 1. Modelvergelijking met de instellingen van de notebook (zonder filters)

(Dit is de uitgangssituatie: 75% content, genre/type-bonus 0.05, geen niveaubonus. De nieuwe standaarden staan in hoofdstuk 6.)

| Model | Candidate P@3 | Candidate NDCG@3 | Full-catalog P@3 | Hit@10 (hele catalogus) |
|---|---|---|---|---|
| willekeurig | 0.489 | 0.747 | 0.006 | 0.056 |
| populariteit | 0.513 | 0.852 | 0.041 | 0.212 |
| content, alleen profiel | 0.510 | 0.829 | 0.019 | 0.151 |
| content, profiel + historie | 0.507 | 0.825 | 0.019 | 0.148 |
| user-based CF | 0.500 | 0.801 | 0.043 | 0.226 |
| **hybride (API-standaard, 75% content)** | 0.513 | 0.845 | 0.022 | 0.188 |

Lezing:
- De *Candidate*-taak is makkelijk: een willekeurige rangschikking haalt al P@3 = 0.49, omdat ongeveer 37% van de
  beoordelingen >= 4 is. Elk model zit dicht bij willekeurig op P@3; alleen NDCG laat verschil zien.
- Op de volledige catalogus doet populariteit het even goed als CF en beter dan de hybride. Alleen
  geobserveerde interacties tellen als treffer, dat bevoordeelt populaire boeken.
- Alle modellen zijn op Hit@10 ruim 3-4x beter dan willekeurig.
- Foutmarge: bij ca. 370 rondes is de standaardfout van P@3 en Hit@10 ongeveer 0.01-0.03. Verschillen kleiner
  dan dat zijn niet betrouwbaar.

## 2. Signaal in de data

| Meting | Uitkomst |
|---|---|
| Correlatie beoordeling vs. interesse-similarity | 0.24 |
| Correlatie beoordeling vs. gemiddelde beoordeling van andere studenten (leave-one-out) | 0.31 |
| Gemiddelde beoordeling bij niveau-match / geen match | 3.46 / 2.73 |
| Idem voor genre-match | 3.57 / 3.00 |
| Idem voor materiaaltype-match | 3.42 / 3.03 |

Het leesniveau is de sterkste voorspeller in de data. Het model gebruikt het alleen als harde filter.

## 3. Filters en niveaubonus (hybride, 3 seeds, 220 rondes, aantal=10)

| Variant | P@3 | Hit@10 | % artikel/blog in top 3 | idem, studenten met voorkeur 'Boek' |
|---|---|---|---|---|
| geen filters | 0.018 | 0.173 | 36% | 13% |
| alleen niveau | 0.026 | 0.218 | 37% | 15% |
| niveau + taal | 0.024 | 0.214 | 37% | 16% |
| alleen leestijd | 0.023 | 0.214 | 97% | 94% |
| alle filters (API-standaard) | 0.036 | 0.245 | 87% | 77% |

Het leestijdfilter (studenten: 15-120 min, boeken: mediaan 418 min) laat vrijwel alleen artikelen en blogs over.
De cijfers lijken beter doordat korte artikelen vaak voorkomen in de data, maar studenten die een boek willen
krijgen artikelen. Dat filter is niet bruikbaar zolang `max_leestijd_min` per sessie bedoeld is.

Zachte niveaubonus in plaats van filter (geen filters, aantal=10):

| bonus_niveau | P@3 | Hit@10 |
|---|---|---|
| 0.0 (notebook) | 0.018 | 0.173 |
| 0.1 | 0.021 | 0.223 |
| 0.2 | 0.030 | 0.273 |
| 0.3 | 0.027 | 0.264 |
| 0.5 | 0.027 | 0.268 |
| 1.0 | 0.036 | 0.282 |

Gewicht content in de hybride (bonus_niveau = 0.3): w=0.50 gaf P@3 0.042 / Hit@10 0.277; w=0.75 gaf 0.027 / 0.264;
w=1.0 gaf 0.018 / 0.186. Zonder bonus: 0.5 en 0.75 liggen binnen de ruis van elkaar.
De instellingen zijn op dezelfde data gekozen als waarop ze getest zijn; de keuze voor 0.2-0.3 is daarom
indicatief, niet bewezen.

## 4. "Lijkt op" (nieuw endpoint, top 3 voor alle 283 boeken)

| Meting | Resultaat | Willekeurig |
|---|---|---|
| Zelfde genre | 76% | 49% |
| Minstens één gedeeld trefwoord (boeken met trefwoorden) | 38% | 4% |
| Zelfde auteur | 3% | n.v.t. |
| Boeken zonder resultaat | 0 | n.v.t. |

## 5. Overig

- Een top-3-aanvraag duurt gemiddeld ca. 7 ms (profiel + 8 geschiedenis-items); opstarten ca. 2 s.
- De hybride gebruikt `hybrid` voor alle testaanvragen; met alleen een profiel en geen geschiedenis `content-based`.
- Studentniveau 3F+ is nu alleen compatibel met boeken met label `3F+` (30 van 283). In de data waarderen 3F-studenten
  3F+ boeken even hoog (3.55) als 3F boeken (3.51), en 3F+-studenten waarderen 2F-3F boeken hoog (3.47).

## 6. Aanbevolen configuratie en eindresultaat

Doel: de beste aanbevelingen op basis van een leesprofiel. Vergeleken met de notebook-instellingen zijn dit de
wijzigingen, in volgorde van effect:

1. Niveau als **zachte bonus** (0.3) in plaats van harde filter.
2. **Type- en genrebonus** verhoogd van 0.05 naar 0.15 (in de data: genre-match 3.57 vs 3.00, type-match 3.42 vs 3.03).
3. Hybride-mix **50% content / 50% CF** in plaats van 75/25.
4. Voor gebruikers **zonder bruikbare CF** (nieuw of te weinig overlap): 20% populariteit in de score.
5. **Geen harde filters** standaard (het leestijdfilter geeft 94-97% artikelen, ook voor studenten die een boek willen).

Stapsgewijze winst (4 seeds, 288 rondes, hele catalogus, geen filters):

| Alleen leesprofiel (nieuwe gebruiker) | P@3 | Hit@10 | NDCG@10 |
|---|---|---|---|
| populariteit (referentie) | 0.034 | 0.160 | 0.071 |
| content zoals notebook | 0.016 | 0.156 | 0.056 |
| + niveaubonus 0.3 | 0.021 | 0.201 | 0.074 |
| + type/genre-bonus 0.15 | 0.023 | 0.222 | 0.079 |
| + populariteit 0.2 | 0.028 | 0.278 | 0.102 |
| + populariteit 0.4 | 0.037 | 0.288 | 0.120 |

| Met geschiedenis (hybride) | P@3 | Hit@10 | NDCG@10 |
|---|---|---|---|
| hybride zoals notebook | 0.023 | 0.170 | 0.068 |
| mix 50/50 + niveau 0.3 | 0.042 | 0.267 | 0.106 |
| + type/genre 0.15 | 0.046 | 0.292 | 0.123 |
| + populariteit 0.2 | 0.056 | 0.302 | 0.133 |

**Waarom populariteit niet hoger of bij de hybride.** Populariteit meebuigen verhoogt de cijfers, maar maakt de lijsten
eenvormig. Met geschiedenis steeg het populairste boek van 17% naar 44% van de lijsten voor +0.012 Hit@10; zonder
geschiedenis ging 0.4 ten koste van variatie (populairste boek in 51% van de lijsten, tegen 28% bij 0.2). Daarom
bleef het laag (0.2). Sinds hoofdstuk 7 geldt dat alleen nog als terugval; de standaard is nu een volledige hybride.

**Controle op toeval.** Beide helften van de studenten (S001-S050 en S051-S100) laten dezelfde richting zien:
Hit@10 zonder geschiedenis 0.167 / 0.146 (notebook) tegen 0.264 / 0.292 (bonussen + populariteit 0.2); met
geschiedenis 0.188 / 0.153 tegen 0.292 / 0.312.

**Eindresultaat met de nieuwe standaarden** (`scripts/evaluate.py`, 5 seeds, 372 rondes):

| Model | Candidate NDCG@3 | Full-catalog P@3 | Hit@10 |
|---|---|---|---|
| willekeurig | 0.747 | 0.006 | 0.056 |
| populariteit | 0.852 | 0.041 | 0.212 |
| user-based CF | 0.801 | 0.043 | 0.226 |
| content, alleen profiel | 0.914 | 0.039 | 0.298 |
| **hybride (API-standaard)** | 0.866 | 0.047 | 0.317 |

Hybride vorige standaard: Hit@10 0.188 en P@3 0.022. Variatie: 129 verschillende boeken in de top 3 over 100
studenten, populairste boek in 19% van de lijsten (vorige standaard: 152 en 14%).

**Voorbehouden.**
- De instellingen zijn gekozen en getest op dezelfde 100 studenten (ca. 12 varianten bekeken). De richting is
  consistent over twee helften, maar de precieze waarden zijn niet onafhankelijk bevestigd.
- Standaardfout bij ca. 300 rondes: ongeveer 0.03 op Hit@10. Verschillen kleiner dan dat zijn ruis.
- Populariteit en CF leren van de dataset. Echte gebruikers kunnen anders lezen; meet opnieuw zodra er
  echte beoordelingen zijn.
- Alleen geobserveerde interacties tellen als treffer. Een goed boek dat niemand in de data heeft gelezen
  telt als fout, wat populaire boeken bevoordeelt.

## 7. Altijd het volledige hybride model (CF op profielgelijkenis)

Klassieke user-based CF heeft beoordelingen van de gebruiker nodig. Hoeveel boeken moet iemand beoordeeld hebben
voordat dat werkt (100 echte studenten, leave-one-student-out, willekeurige n boeken uit hun eigen geschiedenis)?

| Beoordeelde boeken | 1 | 2 | 3 | 5 | 8 | 12 |
|---|---|---|---|---|---|---|
| CF kan voorspellen voor | 0% | 27% | 61% | 96% | 100% | 100% |

Een nieuwe gebruiker kreeg dus `content-based` (plus 20% populariteit). Dat is nu vervangen: zonder bruikbare
beoordelingen zijn de buren de 10 referentiestudenten met het meest vergelijkbare leesprofiel (niveau 0.4,
interesses 0.3, genre 0.15, type 0.15), en rekent de CF-helft daarmee. Hybride 50/50 met content.

Nieuwe gebruiker, alleen leesprofiel (4 seeds, 288 rondes, hele catalogus):

| Variant | Hit@10 | NDCG@10 | P@3 | verschillende boeken in top 3 |
|---|---|---|---|---|
| content + 20% populariteit (vorige) | 0.278 | 0.102 | 0.028 | 60 |
| **hybride met profiel-CF, 10 buren** | 0.260 | 0.106 | 0.038 | 69 |
| hybride met profiel-CF, 25 buren | 0.260 | 0.094 | 0.030 | 57 |
| hybride met profiel-CF, 50 buren | 0.271 | 0.101 | 0.030 | 52 |

De varianten zijn binnen de ruis gelijk (standaardfout Hit@10 ca. 0.03): met profiel-CF is het model
echt hybride zonder meetbaar verlies voor nieuwe gebruikers. 10 buren is gekozen omdat dat ook bij de rating-CF
wordt gebruikt en de meeste variatie geeft.

Volledige run met de nieuwe standaard (5 seeds, 372 rondes): alle 744 hybride-aanvragen gebruikten `hybrid`.

| Model | Candidate NDCG@3 | Full-catalog P@3 | Hit@10 |
|---|---|---|---|
| hybride, alleen leesprofiel (nieuwe gebruiker) | 0.892 | 0.041 | 0.290 |
| hybride, profiel + geschiedenis | 0.866 | 0.047 | 0.317 |

Voorbehoud: de studentprofielen in de dataset hebben 18 verschillende interesses; de thema's in de webapp komen uit
de catalogus. Die overlappen deels. Niveau, genre en type, die samen 70% van het gewicht hebben, werken ongeacht de
interessewoorden. Meet opnieuw met echte webapp-gebruikers.
