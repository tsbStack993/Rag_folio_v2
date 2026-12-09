import re
import threading
from typing import Any

MODEL_NAME = "facebook/nllb-200-distilled-600M"
OUTPUT_DIR = "./models/nllb-200-600m-int8"
MAX_INPUT_TOKENS = 500

_model_lock = threading.RLock()
_tokenizer: Any | None = None
_translator: Any | None = None


def contains_burmese(text: str) -> bool:
    return any(
        "\u1000" <= character <= "\u109f"
        or "\uaa60" <= character <= "\uaa7f"
        for character in text
    )


def _load_model() -> tuple[Any, Any]:
    global _tokenizer, _translator

    if _tokenizer is not None and _translator is not None:
        return _tokenizer, _translator

    with _model_lock:
        if _tokenizer is not None and _translator is not None:
            return _tokenizer, _translator

        import ctranslate2
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_NAME,
                local_files_only=True,
            )
        except (OSError, ValueError):
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    OUTPUT_DIR,
                    local_files_only=True,
                )
            except (OSError, ValueError) as output_dir_error:
                raise RuntimeError(
                    "The NLLB tokenizer is unavailable locally; translation cannot run offline."
                ) from output_dir_error

        translator = ctranslate2.Translator(OUTPUT_DIR, device="cpu")

        _tokenizer = tokenizer
        _translator = translator
        return _tokenizer, _translator


def _split_line(line: str, tokenizer: Any) -> list[str]:
    if not line:
        return []

    segments: list[str] = []
    current = ""
    for piece in re.findall(r"\S+\s*", line):
        candidate = current + piece
        if len(tokenizer.encode(candidate)) <= MAX_INPUT_TOKENS:
            current = candidate
            continue

        if current:
            segments.append(current)
            current = ""

        if len(tokenizer.encode(piece)) <= MAX_INPUT_TOKENS:
            current = piece
            continue

        tokens = tokenizer.tokenize(piece)
        for offset in range(0, len(tokens), MAX_INPUT_TOKENS):
            token_text = tokenizer.convert_tokens_to_string(
                tokens[offset : offset + MAX_INPUT_TOKENS]
            )
            if token_text:
                segments.append(token_text)

    if current:
        segments.append(current)
    return segments


def _translate(text: str, source_language: str, target_language: str) -> str:
    if not text:
        return text

    with _model_lock:
        tokenizer, translator = _load_model()
        tokenizer.src_lang = source_language
        translated_lines: list[str] = []
        for line in text.split("\n"):
            translated_segments: list[str] = []
            for segment in _split_line(line, tokenizer):
                source_tokens = tokenizer.convert_ids_to_tokens(
                    tokenizer.encode(segment)
                )
                results = translator.translate_batch(
                    [source_tokens],
                    target_prefix=[[target_language]],
                    beam_size=4,
                )
                translated_tokens = results[0].hypotheses[0][1:]
                translated_segments.append(
                    tokenizer.decode(
                        tokenizer.convert_tokens_to_ids(translated_tokens),
                        skip_special_tokens=True,
                    )
                )
            translated_lines.append(" ".join(translated_segments))
        return "\n".join(translated_lines)


def translate_my_to_en(text: str) -> str:
    return _translate(text, "mya_Mymr", "eng_Latn")


def translate_en_to_my(text: str) -> str:
    return _translate(text, "eng_Latn", "mya_Mymr")
