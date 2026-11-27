from __future__ import annotations

import unicodedata


def canonicalize_email(value: object) -> str:
    """Return the one stored and compared form of an email identity.

    NFKC prevents visually equivalent Unicode forms from becoming
    separate accounts. Case folding is stronger and more consistent
    across Python-supported Unicode than calling lower() in scattered
    request paths.

    This is identity canonicalization, not complete address-format
    validation. Signup validation remains a separate security control.
    """
    if not isinstance(value, str):
        return ""

    canonical = (
        unicodedata.normalize("NFKC", value)
        .strip()
        .casefold()
    )

    if not canonical:
        return ""

    if any(
        unicodedata.category(character).startswith("C")
        for character in canonical
    ):
        return ""

    return canonical


MAXIMUM_DISPLAY_NAME_LENGTH = 80


class DisplayNamePolicyError(ValueError):
    """Raised when a public account name is unsafe."""


def validate_display_name(value: object) -> str:
    """Normalize a human name while rejecting email-body abuse."""

    if not isinstance(value, str):
        raise DisplayNamePolicyError(
            "Name must be text"
        )

    normalized = unicodedata.normalize("NFKC", value)

    # Check the original normalized text before split() can turn
    # newlines, tabs, bidi controls, or other control input into spaces.
    if any(
        unicodedata.category(character).startswith("C")
        for character in normalized
    ):
        raise DisplayNamePolicyError(
            "Name contains unsupported control characters"
        )

    normalized = " ".join(normalized.split())

    if not normalized:
        raise DisplayNamePolicyError(
            "Name is required"
        )

    if len(normalized) > MAXIMUM_DISPLAY_NAME_LENGTH:
        raise DisplayNamePolicyError(
            "Name must contain at most 80 characters"
        )

    folded = normalized.casefold()
    if (
        "://" in folded
        or "www." in folded
        or folded.startswith("http:")
        or folded.startswith("https:")
    ):
        raise DisplayNamePolicyError(
            "Name cannot contain a web address"
        )

    return normalized
