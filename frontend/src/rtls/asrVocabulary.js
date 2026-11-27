const MAX_ASR_VOCABULARY_TERMS = 16;
const MAX_ASR_VOCABULARY_TERM_LENGTH = 64;

const CONTROL_OR_SURROGATE = /[\p{Cc}\p{Cs}]/u;
const FORMAT_CHARACTER = /\p{Cf}/u;
const ALLOWED_JOINERS = new Set(["\u200c", "\u200d"]);

function valuesFrom(source) {
  if (Array.isArray(source)) return source;

  if (typeof source === "string") {
    return source.split(/[\n,،]/u);
  }

  return [];
}

function hasUnsafeCharacter(value) {
  for (const character of value) {
    if (CONTROL_OR_SURROGATE.test(character)) return true;

    if (
      FORMAT_CHARACTER.test(character) &&
      !ALLOWED_JOINERS.has(character)
    ) {
      return true;
    }
  }

  return false;
}

export function normalizeAsrVocabulary(...sources) {
  const normalized = [];
  const seen = new Set();

  for (const source of sources) {
    for (const raw of valuesFrom(source)) {
      if (typeof raw !== "string") continue;

      const term = raw.normalize("NFKC").trim();

      if (!term) continue;
      if ([...term].length > MAX_ASR_VOCABULARY_TERM_LENGTH) {
        continue;
      }
      if (hasUnsafeCharacter(term)) continue;
      if (seen.has(term)) continue;

      normalized.push(term);
      seen.add(term);

      if (normalized.length === MAX_ASR_VOCABULARY_TERMS) {
        return normalized;
      }
    }
  }

  return normalized;
}

export function resolveAsrVocabulary({
  language,
  configured = [],
  profile = null,
} = {}) {
  const snakeLanguageMap =
    profile?.asr_vocabulary_by_language;
  const camelLanguageMap =
    profile?.asrVocabularyByLanguage;

  const spokenNameSnake =
    profile?.spoken_name_by_language?.[language];
  const spokenNameCamel =
    profile?.spokenNameByLanguage?.[language];

  return normalizeAsrVocabulary(
    // A deliberately supplied spoken name is the highest-value hint.
    // Put it first so general consultation vocabulary cannot truncate it.
    spokenNameSnake,
    spokenNameCamel,
    configured,
    snakeLanguageMap?.[language],
    camelLanguageMap?.[language],
    profile?.asr_vocabulary,
    profile?.asrVocabulary,
  );
}

export {
  MAX_ASR_VOCABULARY_TERMS,
  MAX_ASR_VOCABULARY_TERM_LENGTH,
};
