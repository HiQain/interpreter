from __future__ import annotations

from dataclasses import dataclass, field


class UnsupportedLanguage(ValueError):
    pass


class LanguageConfigurationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    code: str
    name: str
    whisper_code: str | None
    nllb_code: str | None
    aliases: tuple[str, ...] = ()
    provider_codes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.code.strip():
            raise LanguageConfigurationError(
                "Canonical language code cannot be empty"
            )
        if not self.name.strip():
            raise LanguageConfigurationError(
                "Language name cannot be empty"
            )


class LanguageRegistry:
    def __init__(
        self,
        languages: tuple[LanguageSpec, ...] | list[LanguageSpec],
    ):
        self._languages: dict[str, LanguageSpec] = {}
        self._aliases: dict[str, LanguageSpec] = {}

        for language in languages:
            canonical = self._normalize(language.code)
            if canonical in self._languages:
                raise LanguageConfigurationError(
                    f"Duplicate language: {language.code}"
                )

            self._languages[canonical] = language

            # Public language codes and aliases must be unique.
            for identifier in (
                language.code,
                *language.aliases,
            ):
                key = self._normalize(identifier)
                existing = self._aliases.get(key)
                if (
                    existing is not None
                    and existing.code != language.code
                ):
                    raise LanguageConfigurationError(
                        f"Duplicate language alias: {identifier}"
                    )
                self._aliases[key] = language

            # Provider codes may intentionally be shared. For
            # example both Chinese scripts use Whisper code "zh".
            # Keep the first deterministic reverse mapping while
            # canonical aliases distinguish zh-Hans and zh-Hant.
            for provider_code in (
                language.whisper_code,
                language.nllb_code,
                *language.provider_codes.values(),
            ):
                if provider_code:
                    self._aliases.setdefault(
                        self._normalize(provider_code),
                        language,
                    )

    def resolve(self, value: str) -> LanguageSpec:
        key = self._normalize(value)
        try:
            return self._aliases[key]
        except KeyError as error:
            raise UnsupportedLanguage(
                f"Unsupported language: {value}"
            ) from error

    def provider_code(
        self,
        provider: str,
        value: str,
    ) -> str:
        language = self.resolve(value)
        provider_key = provider.strip().lower()

        if provider_key == "whisper":
            code = language.whisper_code
        elif provider_key == "nllb":
            code = language.nllb_code
        else:
            code = language.provider_codes.get(provider_key)

        if not code:
            display_name = {
                "whisper": "Whisper",
                "nllb": "NLLB",
            }.get(provider_key, provider)

            raise UnsupportedLanguage(
                f"{display_name} is not configured for: {value}"
            )
        return code

    def nllb_code(self, value: str) -> str:
        return self.provider_code("nllb", value)

    def whisper_code(self, value: str) -> str:
        return self.provider_code("whisper", value)

    def supports(self, value: str) -> bool:
        try:
            self.resolve(value)
        except UnsupportedLanguage:
            return False
        return True

    @property
    def languages(self) -> tuple[LanguageSpec, ...]:
        return tuple(self._languages.values())

    @staticmethod
    def _normalize(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise UnsupportedLanguage(
                "Language code cannot be empty"
            )
        return value.strip().lower().replace("_", "-")


DEFAULT_LANGUAGES = (
    LanguageSpec(
        "en", "English", "en", "eng_Latn",
        ("eng", "en-us", "en-gb"),
        {"indictrans2": "eng_Latn", "translategemma": "en"},
    ),
    LanguageSpec(
        "ur", "Urdu", "ur", "urd_Arab",
        ("urd", "ur-pk"),
        {"indictrans2": "urd_Arab", "translategemma": "ur"},
    ),
    LanguageSpec(
        "es", "Spanish", "es", "spa_Latn",
        ("spa", "es-es", "es-mx"),
    ),
    LanguageSpec(
        "zh-hans", "Chinese (Simplified)", "zh", "zho_Hans",
        ("zh", "zh-cn", "cmn", "chinese"),
    ),
    LanguageSpec(
        "zh-hant", "Chinese (Traditional)", "zh", "zho_Hant",
        ("zh-tw", "zh-hk"),
    ),
    LanguageSpec(
        "ar", "Arabic", "ar", "arb_Arab",
        ("ara",),
    ),
    LanguageSpec(
        "hi", "Hindi", "hi", "hin_Deva",
        ("hin", "hi-in"),
        {"indictrans2": "hin_Deva"},
    ),
    LanguageSpec(
        "bn", "Bengali", "bn", "ben_Beng",
        ("ben", "bangla"),
        {"indictrans2": "ben_Beng"},
    ),
    LanguageSpec(
        "pa", "Punjabi", "pa", "pan_Guru",
        ("pan", "pa-in"),
        {"indictrans2": "pan_Guru"},
    ),
    LanguageSpec(
        "fr", "French", "fr", "fra_Latn",
        ("fra", "fre"),
    ),
    LanguageSpec(
        "de", "German", "de", "deu_Latn",
        ("deu", "ger"),
    ),
    LanguageSpec(
        "pt", "Portuguese", "pt", "por_Latn",
        ("por", "pt-br", "pt-pt"),
    ),
    LanguageSpec(
        "it", "Italian", "it", "ita_Latn",
        ("ita",),
    ),
    LanguageSpec(
        "ru", "Russian", "ru", "rus_Cyrl",
        ("rus",),
    ),
    LanguageSpec(
        "tr", "Turkish", "tr", "tur_Latn",
        ("tur",),
    ),
    LanguageSpec(
        "id", "Indonesian", "id", "ind_Latn",
        ("ind",),
    ),
)


default_language_registry = LanguageRegistry(
    DEFAULT_LANGUAGES
)
