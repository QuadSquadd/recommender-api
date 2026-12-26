"""Tekstopschoning, identiek aan de notebook.

Volgorde: kleine letters -> leestekens weg -> losse getallen weg ->
stopwoorden weg -> lemmatiseren met spaCy (nl_core_news_lg).

Catalogustekst (bij het bouwen) en het profiel van een gebruiker (in de API)
MOETEN door dezelfde opschoning, anders vallen de termen niet samen.
"""
from __future__ import annotations

import os
import re
import threading
from functools import lru_cache

import pandas as pd

from . import config


class Lemmatizer:
    """spaCy-lemmatiser. Met RECOMMENDER_LEMMATIZER=simple wordt niet gelemmatiseerd (alleen tests)."""

    def __init__(self, mode: str | None = None, model: str = config.SPACY_MODEL):
        self.mode = (mode or os.getenv("RECOMMENDER_LEMMATIZER", "spacy")).lower()
        self._lock = threading.Lock()
        self._nlp = None
        if self.mode == "spacy":
            import spacy

            # Volledige pipeline laten staan: zo zijn de lemma's gelijk aan die in de notebook.
            self._nlp = spacy.load(model)
        elif self.mode != "simple":
            raise ValueError("Onbekende lemmatizer-modus: {!r}".format(self.mode))

    def __call__(self, text: str) -> str:
        if self._nlp is None:
            return text
        with self._lock:
            doc = self._nlp(text)
        return " ".join(token.lemma_ for token in doc if not token.is_punct)


class TextPreprocessor:
    def __init__(self, stopwords, lemmatizer: Lemmatizer):
        self.stopwords = frozenset(str(word).lower() for word in stopwords)
        self.lemmatizer = lemmatizer
        self._cached = lru_cache(maxsize=4096)(self._process)

    def _process(self, text: str) -> str:
        text = re.sub(r"[^\w\s]", " ", text.lower())
        text = re.sub(r"\b\d+\b", " ", text)
        words = [word for word in text.split() if word.lower() not in self.stopwords]
        return self.lemmatizer(" ".join(words)).lower()

    def __call__(self, text) -> str:
        if text is None or (not isinstance(text, str) and pd.isna(text)):
            return ""
        return self._cached(str(text))
