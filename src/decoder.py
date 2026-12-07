"""Constrained decoding engine and prompt builder for LLM function calling."""

import json

from pydantic import BaseModel, ConfigDict

from src.models import FunctionDefinition
from src.vocab import Vocabulary

_NUMERIC_START_CHARS = frozenset("-+0123456789.eE,}")


def _format_function_catalog_entry(func: FunctionDefinition) -> str:
    """Serialize one FunctionDefinition into a compact JSON schema line."""
    schema_dict = {
        "name": func.name,
        "description": func.description,
        "parameters": {
            param_name: param_spec.model_dump(exclude_none=True)
            for param_name, param_spec in func.parameters.items()
        },
    }
    return json.dumps(schema_dict, ensure_ascii=False)


def build_prompt(
    functions: list[FunctionDefinition], user_prompt: str
) -> str:
    """Build a Qwen3 ChatML prompt primed at the start of the JSON call.

    Uses Qwen3's empty `<think>\\n\\n</think>\\n` block to disable chain-of-
    thought overhead and stops right at `{"name": ` so constrained decoding
    immediately selects a valid function name.

    Args:
        functions: Available FunctionDefinition schemas.
        user_prompt: Natural-language request to translate.

    Returns:
        Formatted prompt string ready for tokenization.
    """
    tools_block = "\n".join(
        _format_function_catalog_entry(fn) for fn in functions
    )
    system_msg = (
        "You are a precise function-calling engine. "
        "Choose the single best tool for the user request and extract "
        "accurate parameter values.\n"
        "Rules:\n"
        "- Output ONLY valid JSON matching: "
        '{"name": "<tool>", "parameters": {...}}\n'
        "- Format 'number' as float with decimals (e.g. 2.0) and "
        "'integer' as whole int (e.g. 4).\n"
        "- Strip outer quotes that merely wrap an argument in the prompt "
        "(e.g. 'hello' -> \"hello\"), unless quotes belong inside the text.\n"
        "- For regex or symbol arguments, output the actual regex pattern "
        "or symbol (e.g. '*' instead of 'asterisks') and escape '\\' as "
        "'\\\\'.\n"
        'Example output: {"name": "fn_demo", "parameters": {"x": 2.0, '
        '"s": "abc"}}\n\n'
        f"Available tools:\n{tools_block}"
    )
    return (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
        '{"name": '
    )


class TokenFilterCache(BaseModel):
    """Pre-indexed subsets of vocabulary tokens for sub-millisecond masking.

    Attributes:
        all_printable: Non-empty tokens with no raw control chars (< 0x20).
        plain_string_ids: Token IDs safe anywhere inside a plain JSON string
            (printable, containing neither '"' nor '\\').
        quote_or_slash_tokens: Printable tokens containing '"' or '\\'.
        numeric_tokens: Printable tokens starting with numeric or delimiter
            characters ('-+0123456789.eE,}').
        by_first_char: Printable tokens grouped by their first character.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    all_printable: list[tuple[int, str]]
    plain_string_ids: list[int]
    quote_or_slash_tokens: list[tuple[int, str]]
    numeric_tokens: list[tuple[int, str]]
    by_first_char: dict[str, list[tuple[int, str]]]

    @classmethod
    def from_vocabulary(cls, vocab: Vocabulary) -> "TokenFilterCache":
        """Categorize all decoded vocabulary tokens once at startup.

        Args:
            vocab: Loaded Vocabulary mapping token IDs to UTF-8 strings.

        Returns:
            Populated TokenFilterCache instance.
        """
        all_printable: list[tuple[int, str]] = []
        plain_string_ids: list[int] = []
        quote_or_slash: list[tuple[int, str]] = []
        numeric_tokens: list[tuple[int, str]] = []
        by_first_char: dict[str, list[tuple[int, str]]] = {}

        for token_id, text in vocab.id_to_text.items():
            if not text or any(ord(ch) < 0x20 for ch in text):
                continue

            entry = (token_id, text)
            all_printable.append(entry)

            first_ch = text[0]
            by_first_char.setdefault(first_ch, []).append(entry)

            if first_ch in _NUMERIC_START_CHARS:
                numeric_tokens.append(entry)

            if '"' in text or "\\" in text:
                quote_or_slash.append(entry)
            else:
                plain_string_ids.append(token_id)

        return cls(
            all_printable=all_printable,
            plain_string_ids=plain_string_ids,
            quote_or_slash_tokens=quote_or_slash,
            numeric_tokens=numeric_tokens,
            by_first_char=by_first_char,
        )
