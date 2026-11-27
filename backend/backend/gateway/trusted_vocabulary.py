from __future__ import annotations

import asyncio
import json
import unicodedata
from collections.abc import Mapping
from typing import Any

from .database import SessionLocal
from .identity import canonicalize_email
from .models import ConsultationAccess, User


MAX_ASR_VOCABULARY_TERMS = 16
MAX_ASR_VOCABULARY_TERM_LENGTH = 64
SAFE_JOINERS = {"\u200c", "\u200d"}


def _decode_mapping(raw: Any) -> Mapping[str, Any]:
    if raw is None:
        return {}

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return {}

    return raw if isinstance(raw, Mapping) else {}


def _language_values(
    mapping: Mapping[str, Any],
    language: str,
) -> list[Any]:
    normalized = (
        str(language or "")
        .strip()
        .lower()
        .replace("_", "-")
    )
    if not normalized:
        return []

    candidates = [normalized]
    base = normalized.split("-", 1)[0]
    if base != normalized:
        candidates.append(base)

    normalized_mapping = {
        str(key).strip().lower().replace("_", "-"): value
        for key, value in mapping.items()
    }

    for candidate in candidates:
        if candidate not in normalized_mapping:
            continue

        value = normalized_mapping[candidate]
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    return []


def _normalize_term(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    term = unicodedata.normalize("NFKC", value)

    # Validate the original normalized value before collapsing
    # whitespace. Otherwise a newline or tab would silently become a
    # regular space and bypass strict server-side provisioning checks.
    unsafe = any(
        unicodedata.category(character) in {"Cc", "Cs"}
        or (
            unicodedata.category(character) == "Cf"
            and character not in SAFE_JOINERS
        )
        for character in term
    )
    if unsafe:
        return None

    term = " ".join(term.split()).strip()

    if (
        not term
        or len(term) > MAX_ASR_VOCABULARY_TERM_LENGTH
    ):
        return None

    return term


def merge_trusted_vocabulary(
    *,
    spoken_names: Any,
    consultation_vocabulary: Any,
    language: str,
) -> tuple[str, ...]:
    """Return bounded trusted hints with the spoken name first."""
    names = _language_values(
        _decode_mapping(spoken_names),
        language,
    )
    terms = _language_values(
        _decode_mapping(consultation_vocabulary),
        language,
    )

    merged: list[str] = []
    seen: set[str] = set()

    for raw in [*names, *terms]:
        term = _normalize_term(raw)
        if term is None or term in seen:
            continue

        merged.append(term)
        seen.add(term)

        if len(merged) >= MAX_ASR_VOCABULARY_TERMS:
            break

    return tuple(merged)


def _normalize_language_code(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Vocabulary language must be a string")

    language = value.strip().lower().replace("_", "-")
    parts = language.split("-")

    if (
        not language
        or len(language) > 32
        or any(
            not part
            or len(part) > 8
            or not part.isalnum()
            for part in parts
        )
    ):
        raise ValueError("Invalid vocabulary language code")

    return language


def serialize_spoken_names(mapping: Any) -> str:
    """Validate a complete language-to-spoken-name mapping."""
    if not isinstance(mapping, Mapping):
        raise ValueError("Spoken names must be a language mapping")

    if len(mapping) > MAX_ASR_VOCABULARY_TERMS:
        raise ValueError("Too many spoken-name languages")

    normalized: dict[str, str] = {}

    for raw_language, raw_name in mapping.items():
        language = _normalize_language_code(raw_language)
        name = _normalize_term(raw_name)

        if name is None:
            raise ValueError(
                f"Invalid spoken name for language {language}"
            )

        normalized[language] = name

    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
    )


def serialize_consultation_vocabulary(mapping: Any) -> str:
    """Validate a complete language-to-terms mapping."""
    if not isinstance(mapping, Mapping):
        raise ValueError(
            "Consultation vocabulary must be a language mapping"
        )

    if len(mapping) > MAX_ASR_VOCABULARY_TERMS:
        raise ValueError("Too many vocabulary languages")

    normalized: dict[str, list[str]] = {}

    for raw_language, raw_terms in mapping.items():
        language = _normalize_language_code(raw_language)

        if not isinstance(raw_terms, (list, tuple)):
            raise ValueError(
                f"Vocabulary for {language} must be a list"
            )

        terms: list[str] = []
        seen: set[str] = set()

        for raw_term in raw_terms:
            term = _normalize_term(raw_term)

            if term is None:
                raise ValueError(
                    f"Invalid vocabulary term for {language}"
                )
            if term in seen:
                continue

            terms.append(term)
            seen.add(term)

            if len(terms) > MAX_ASR_VOCABULARY_TERMS:
                raise ValueError(
                    f"Too many vocabulary terms for {language}"
                )

        normalized[language] = terms

    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
    )


class TrustedASRVocabularyResolver:
    """Resolve hints only from assigned server-side records."""

    def __init__(self, *, session_factory=SessionLocal):
        self.session_factory = session_factory

    async def resolve(
        self,
        *,
        participant_id: str,
        consultation_id: str,
        role: str,
        language: str,
    ) -> tuple[str, ...]:
        return await asyncio.to_thread(
            self._resolve_sync,
            participant_id,
            consultation_id,
            role,
            language,
        )

    def _resolve_sync(
        self,
        participant_id: str,
        consultation_id: str,
        role: str,
        language: str,
    ) -> tuple[str, ...]:
        participant_id = canonicalize_email(
            participant_id
        )
        consultation_id = str(
            consultation_id or ""
        ).strip()
        role = str(role or "").strip().lower()
        language = str(language or "").strip()

        if (
            not participant_id
            or not consultation_id
            or role not in {"patient", "doctor"}
            or not language
        ):
            return ()

        database = self.session_factory()
        try:
            access = (
                database.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == consultation_id
                )
                .first()
            )
            if access is None:
                return ()

            assigned = {
                "patient": access.patient_email,
                "doctor": access.doctor_email,
            }.get(role)

            if (
                canonicalize_email(assigned)
                != participant_id
            ):
                return ()

            user = (
                database.query(User)
                .filter(User.email == participant_id)
                .first()
            )
            if user is None:
                return ()

            return merge_trusted_vocabulary(
                spoken_names=user.spoken_names_json,
                consultation_vocabulary=(
                    access.asr_vocabulary_json
                ),
                language=language,
            )
        finally:
            database.close()
