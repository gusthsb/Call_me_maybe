"""Constrained decoding engine and prompt builder for LLM function calling."""

import json
from pathlib import Path

import numpy as np
from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, ConfigDict, Field

from src.constraints import (
    PrefixStatus,
    check_container_buffer,
    check_integer_buffer,
    check_literal_choices,
    check_number_buffer,
    check_string_buffer,
)
from src.models import (
    FunctionCallOutput,
    FunctionDefinition,
    ParameterSpec,
)
from src.vocab import Vocabulary

_NUMERIC_START_CHARS = frozenset("-+0123456789.eE,}")
_SAFE_BUFFER_MARGIN = 448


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
    """Build a Qwen3 ChatML prompt stopping right before the JSON payload.

    Uses Qwen3's empty `<think>\\n\\n</think>\\n` block to disable chain-of-
    thought overhead so constrained decoding immediately generates JSON.

    Args:
        functions: Available FunctionDefinition schemas.
        user_prompt: Natural-language request to translate.

    Returns:
        Formatted ChatML prompt string ready for tokenization.
    """
    tools_block = "\n".join(
        _format_function_catalog_entry(fn) for fn in functions
    )
    system_msg = (
        "Select the best tool and extract exact parameters as JSON: "
        '{"name": "<tool>", "parameters": {...}}\n'
        "Rules: 'number' is float (e.g. 2.0), 'integer' is int (e.g. 4); "
        "preserve exact string characters (escape \\\\ and \\\", drop only "
        "outer wrapping quotes); for regex substitution, 'replacement' "
        "applies per match (e.g. '*').\n"
        f"Tools:\n{tools_block}"
    )
    return (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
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


def _load_llm_safely(model_name: str) -> Small_LLM_Model:
    """Instantiate Small_LLM_Model with graceful CUDA/CPU fallbacks."""
    try:
        return Small_LLM_Model(model_name=model_name)
    except ValueError as exc:
        if "accelerate" in str(exc):
            try:
                return Small_LLM_Model(model_name=model_name, device="cuda:0")
            except Exception:
                return Small_LLM_Model(model_name=model_name, device="cpu")
        raise
    except Exception:
        return Small_LLM_Model(model_name=model_name, device="cpu")


def _enum_choices_for_spec(spec: ParameterSpec) -> list[str]:
    """Build space-prefixed JSON literal strings for an enum parameter."""
    assert spec.enum is not None
    rendered: list[str] = []
    for item in spec.enum:
        if spec.type == "number" and isinstance(item, int) and not isinstance(
            item, bool
        ):
            rendered.append(" " + json.dumps(float(item)))
        else:
            rendered.append(" " + json.dumps(item, ensure_ascii=False))
    return rendered


def _longest_common_prefix(strings: list[str]) -> str:
    """Return the longest common prefix shared by a non-empty list."""
    if not strings:
        return ""
    first = min(strings)
    last = max(strings)
    idx = 0
    limit = min(len(first), len(last))
    while idx < limit and first[idx] == last[idx]:
        idx += 1
    return first[:idx]


def _value_prefix_for_spec(spec: ParameterSpec) -> str:
    """Return deterministic prefix placed right after ':' for a parameter."""
    if spec.enum is not None or spec.type in (
        "string",
        "boolean",
        "array",
        "object",
    ):
        return ""
    return " "


class ConstrainedDecoder(BaseModel):
    """Schema-guided token-by-token JSON function-call generator.

    Attributes:
        model: Loaded Small_LLM_Model wrapper instance.
        vocab: Decoded BPE Vocabulary map.
        cache: Pre-indexed TokenFilterCache for fast logit masking.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True, extra="forbid"
    )

    model: Small_LLM_Model
    vocab: Vocabulary
    cache: TokenFilterCache
    string_mid_cache: dict[str, list[int]] = Field(default_factory=dict)

    @classmethod
    def from_model_name(
        cls, model_name: str = "Qwen/Qwen3-0.6B"
    ) -> "ConstrainedDecoder":
        """Load the LLM, its vocabulary, and build the token filter cache."""
        llm = _load_llm_safely(model_name)
        vocab_path = Path(llm.get_path_to_vocab_file())
        vocab = Vocabulary.from_vocab_file(vocab_path)
        cache = TokenFilterCache.from_vocabulary(vocab)
        return cls(model=llm, vocab=vocab, cache=cache)

    def _encode_ids(self, text: str) -> list[int]:
        """Encode text into a plain Python list of token IDs via public SDK."""
        tensor = self.model.encode(text)
        ids: list[int] = tensor[0].tolist()
        return ids

    def _pick_masked_token(
        self, input_ids: list[int], allowed_ids: list[int]
    ) -> int:
        """Mask invalid tokens to -inf and pick the highest-logit valid ID."""
        if not allowed_ids:
            raise ValueError("Constrained decoder found zero valid tokens.")
        if len(allowed_ids) == 1:
            return allowed_ids[0]

        logits = np.asarray(
            self.model.get_logits_from_input_ids(input_ids), dtype=np.float32
        )
        ids = np.asarray(allowed_ids, dtype=np.intp)
        ids = ids[(ids >= 0) & (ids < logits.shape[0])]
        if ids.size == 0:
            raise ValueError("No valid token IDs inside model logits bounds.")

        masked = np.full(logits.shape, -np.inf, dtype=np.float32)
        masked[ids] = logits[ids]
        return int(np.argmax(masked))

    def _allowed_for_choices(
        self, buffer: str, choices: list[str], next_literal: str
    ) -> list[int]:
        """Collect valid next token IDs for fixed literal choices."""
        possible_first_chars: set[str] = set()
        buf_len = len(buffer)
        for choice in choices:
            full = choice + next_literal
            if full.startswith(buffer) and len(full) > buf_len:
                possible_first_chars.add(full[buf_len])

        allowed: list[int] = []
        for ch in possible_first_chars:
            for tid, text in self.cache.by_first_char.get(ch, []):
                if check_literal_choices(
                    buffer + text, choices, next_literal
                ).is_valid:
                    allowed.append(tid)
        return allowed

    def _allowed_for_string(
        self, buffer: str, next_literal: str
    ) -> list[int]:
        """Collect valid next token IDs for a JSON string literal."""
        if len(buffer) == 0:
            return [
                tid
                for tid, text in self.cache.by_first_char.get(" ", [])
                if check_string_buffer(text, next_literal).is_valid
            ]
        if len(buffer) == 1:
            return [
                tid
                for tid, text in self.cache.by_first_char.get('"', [])
                if check_string_buffer(buffer + text, next_literal).is_valid
            ]

        probe = check_string_buffer(buffer + "z", next_literal)
        if probe.is_valid and len(buffer) < _SAFE_BUFFER_MARGIN:
            cached = self.string_mid_cache.get(next_literal)
            if cached is not None:
                return cached
            allowed = list(self.cache.plain_string_ids)
            for tid, text in self.cache.quote_or_slash_tokens:
                if check_string_buffer(' "' + text, next_literal).is_valid:
                    allowed.append(tid)
            self.string_mid_cache[next_literal] = allowed
            return allowed

        return [
            tid
            for tid, text in self.cache.all_printable
            if check_string_buffer(buffer + text, next_literal).is_valid
        ]

    def _decode_slot(
        self,
        prompt_ids: list[int],
        json_prefix: str,
        spec: ParameterSpec | None,
        choices: list[str] | None,
        next_literal: str,
    ) -> tuple[str, int]:
        """Autoregressively decode one constrained JSON value slot.

        Fast-forwards deterministic prefixes (common prefixes across literal
        choices, unique remaining choice, and opening delimiters for strings
        and containers) to avoid redundant LLM forward passes.

        Returns:
            Tuple of (complete_slot_buffer, consumed_next_literal_chars).
        """
        buffer = ""
        if choices is None and spec is not None:
            if spec.type == "string":
                buffer = ' "'
            elif spec.type == "array":
                buffer = " ["
            elif spec.type == "object":
                buffer = " {"

        current_ids = prompt_ids + self._encode_ids(json_prefix + buffer)

        while True:
            if choices is not None:
                matching = [c for c in choices if c.startswith(buffer)]
                if len(matching) == 1:
                    return matching[0], 0
                if len(matching) > 1:
                    lcp = _longest_common_prefix(matching)
                    if len(lcp) > len(buffer):
                        buffer = lcp
                        current_ids = prompt_ids + self._encode_ids(
                            json_prefix + buffer
                        )
                allowed = self._allowed_for_choices(
                    buffer, choices, next_literal
                )
            elif spec is not None and spec.type == "string":
                allowed = self._allowed_for_string(buffer, next_literal)
            elif spec is not None and spec.type == "integer":
                allowed = [
                    tid
                    for tid, text in self.cache.numeric_tokens
                    if check_integer_buffer(
                        buffer + text, next_literal
                    ).is_valid
                ]
            elif spec is not None and spec.type == "number":
                allowed = [
                    tid
                    for tid, text in self.cache.numeric_tokens
                    if check_number_buffer(
                        buffer + text, next_literal
                    ).is_valid
                ]
            elif spec is not None and spec.type in ("array", "object"):
                open_ch = "[" if spec.type == "array" else "{"
                close_ch = "]" if spec.type == "array" else "}"
                candidates = (
                    self.cache.by_first_char.get(" ", [])
                    if not buffer
                    else self.cache.all_printable
                )
                allowed = [
                    tid
                    for tid, text in candidates
                    if check_container_buffer(
                        buffer + text, open_ch, close_ch, next_literal
                    ).is_valid
                ]
            else:
                raise ValueError(f"Unsupported parameter spec: {spec!r}")

            chosen_id = self._pick_masked_token(current_ids, allowed)
            token_text = self.vocab.id_to_text[chosen_id]
            buffer += token_text
            current_ids.append(chosen_id)

            status = self._evaluate_buffer(
                buffer, spec, choices, next_literal
            )
            if status.is_complete:
                return buffer, status.consumed_next

    @staticmethod
    def _evaluate_buffer(
        buffer: str,
        spec: ParameterSpec | None,
        choices: list[str] | None,
        next_literal: str,
    ) -> PrefixStatus:
        """Evaluate completion status of buffer after appending a token."""
        if choices is not None:
            return check_literal_choices(buffer, choices, next_literal)
        assert spec is not None
        if spec.type == "string":
            return check_string_buffer(buffer, next_literal)
        if spec.type == "integer":
            return check_integer_buffer(buffer, next_literal)
        if spec.type == "array":
            return check_container_buffer(buffer, "[", "]", next_literal)
        if spec.type == "object":
            return check_container_buffer(buffer, "{", "}", next_literal)
        return check_number_buffer(buffer, next_literal)

    def generate_call(
        self, user_prompt: str, functions: list[FunctionDefinition]
    ) -> FunctionCallOutput:
        """Translate a natural-language prompt into a validated function call.

        Args:
            user_prompt: Input prompt string from function_calling_tests.json.
            functions: Available FunctionDefinition schemas.

        Returns:
            Validated FunctionCallOutput guaranteed to match target schema.
        """
        prompt_ids = self._encode_ids(build_prompt(functions, user_prompt))
        fn_map = {fn.name: fn for fn in functions}

        json_text = '{"name":'
        name_choices = [f' "{fn.name}"' for fn in functions]
        params_open = ', "parameters": {'

        name_buf, consumed = self._decode_slot(
            prompt_ids,
            json_text,
            spec=None,
            choices=name_choices,
            next_literal=params_open,
        )
        json_text += name_buf + params_open[consumed:]

        raw_name_json = name_buf[: len(name_buf) - consumed].strip()
        selected_name = str(json.loads(raw_name_json))
        selected_fn = fn_map[selected_name]
        param_items = list(selected_fn.parameters.items())

        if not param_items:
            json_text += "}}"
        else:
            first_key, first_spec = param_items[0]
            json_text += f'"{first_key}":{_value_prefix_for_spec(first_spec)}'

            for idx, (_, spec) in enumerate(param_items):
                if idx + 1 < len(param_items):
                    nxt_key, nxt_spec = param_items[idx + 1]
                    next_lit = (
                        f', "{nxt_key}":{_value_prefix_for_spec(nxt_spec)}'
                    )
                else:
                    next_lit = "}}"

                slot_choices: list[str] | None = None
                if spec.enum is not None:
                    slot_choices = _enum_choices_for_spec(spec)
                elif spec.type == "boolean":
                    slot_choices = [" true", " false"]

                slot_buf, consumed = self._decode_slot(
                    prompt_ids,
                    json_text,
                    spec=spec,
                    choices=slot_choices,
                    next_literal=next_lit,
                )
                json_text += slot_buf + next_lit[consumed:]

        parsed_obj = json.loads(json_text)
        raw_params = parsed_obj.get("parameters")
        if not isinstance(raw_params, dict):
            raise ValueError("Decoded parameters field is not a JSON object.")

        output = FunctionCallOutput(
            prompt=user_prompt,
            name=str(parsed_obj["name"]),
            parameters=raw_params,
        )
        output.validate_against_definition(selected_fn)
        return output
