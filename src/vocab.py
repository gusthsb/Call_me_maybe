"""Vocabulary loader and Byte-Level BPE token-to-string decoder."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict


def _build_byte_decoder() -> dict[str, int]:
    """Build the inverse GPT-2/Qwen byte-level BPE mapping (char -> byte).

    Maps each of the 256 printable Unicode symbols used in vocab.json back
    to its original raw byte value (0..255), e.g. 'Ġ' -> 32 (space) and
    'Ċ' -> 10 (newline).

    Returns:
        Dictionary mapping single Unicode characters to byte integers (0..255).
    """
    printable: list[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_codepoints: list[int] = list(printable)
    extra_offset = 0

    for byte_val in range(256):
        if byte_val not in printable:
            printable.append(byte_val)
            unicode_codepoints.append(256 + extra_offset)
            extra_offset += 1

    return {
        chr(codepoint): byte_val
        for byte_val, codepoint in zip(printable, unicode_codepoints)
    }


def decode_bpe_token(
    raw_token: str, byte_decoder: dict[str, int]
) -> str | None:
    """Convert a raw vocab.json token string into its real UTF-8 text.

    Args:
        raw_token: Token key as stored in vocab.json (e.g. 'Ġ"').
        byte_decoder: Character-to-byte lookup from _build_byte_decoder().

    Returns:
        Decoded UTF-8 string, or None if the token is an incomplete UTF-8
        multi-byte fragment or contains unknown BPE symbols.
    """
    try:
        raw_bytes = bytes(byte_decoder[ch] for ch in raw_token)
        return raw_bytes.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


class Vocabulary(BaseModel):
    """Validated mapping between LLM token IDs and decoded text strings.

    Attributes:
        id_to_text: Mapping from token ID to its decoded UTF-8 string.
        raw_vocab_size: Total number of entries read from vocab.json.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id_to_text: dict[int, str]
    raw_vocab_size: int

    @classmethod
    def from_vocab_file(cls, vocab_path: Path) -> "Vocabulary":
        """Load vocab.json and decode all complete UTF-8 BPE tokens.

        Args:
            vocab_path: Path from Small_LLM_Model.get_path_to_vocab_file.

        Returns:
            Initialized Vocabulary instance.

        Raises:
            FileNotFoundError: If vocab_path does not exist.
            OSError: If vocab_path cannot be read.
            ValueError: If vocab.json is malformed or not a valid token map.
        """
        if not vocab_path.exists() or not vocab_path.is_file():
            raise FileNotFoundError(
                f"Vocabulary file not found: '{vocab_path}'."
            )

        try:
            with vocab_path.open("r", encoding="utf-8") as file_handle:
                raw_vocab = json.load(file_handle)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in vocabulary file '{vocab_path}': {exc.msg}."
            ) from exc
        except OSError as exc:
            raise OSError(
                f"Could not read vocabulary file '{vocab_path}': {exc}"
            ) from exc

        if not isinstance(raw_vocab, dict) or len(raw_vocab) == 0:
            raise ValueError(
                f"Expected non-empty JSON object in '{vocab_path}'."
            )

        byte_decoder = _build_byte_decoder()
        decoded_map: dict[int, str] = {}

        for raw_token, token_id in raw_vocab.items():
            if not isinstance(raw_token, str) or not isinstance(token_id, int):
                raise ValueError(
                    "Vocabulary entries must map token strings to integer IDs."
                )
            text = decode_bpe_token(raw_token, byte_decoder)
            if text is not None:
                decoded_map[token_id] = text

        return cls(id_to_text=decoded_map, raw_vocab_size=len(raw_vocab))
