"""Unit tests for BPE vocabulary decoding and JSON prefix constraints."""

import json
from pathlib import Path

import pytest

from src.constraints import (
    check_container_buffer,
    check_integer_buffer,
    check_literal_choices,
    check_number_buffer,
    check_string_buffer,
)
from src.vocab import Vocabulary


def test_vocabulary_decodes_bpe_spaces_newlines_and_utf8(
    tmp_path: Path,
) -> None:
    """Decode GPT-2/Qwen byte-level BPE tokens and skip broken UTF-8 bytes."""
    vocab_file = tmp_path / "vocab.json"
    vocab_data = {
        '{"': 1,
        'Ġ"': 2,
        "Ċ": 3,
        "Ã£": 4,
        "Ã": 5,  # Incomplete 2-byte UTF-8 sequence (0xC3 alone) -> skipped
    }
    vocab_file.write_text(
        json.dumps(vocab_data, ensure_ascii=False), encoding="utf-8"
    )

    vocab = Vocabulary.from_vocab_file(vocab_file)
    assert vocab.raw_vocab_size == 5
    assert vocab.id_to_text[1] == '{"'
    assert vocab.id_to_text[2] == ' "'
    assert vocab.id_to_text[3] == "\n"
    assert vocab.id_to_text[4] == "ã"
    assert 5 not in vocab.id_to_text

    with pytest.raises(FileNotFoundError):
        Vocabulary.from_vocab_file(tmp_path / "no_vocab.json")


def test_integer_and_float_buffer_constraints() -> None:
    """Validate integer vs float rules including negative and large numbers."""
    assert check_integer_buffer("-42,", ', "b": ').is_complete
    assert not check_integer_buffer("01", "}}").is_valid
    assert not check_integer_buffer("-,", "}}").is_valid

    # Float ('number') requires decimal point: '2,' is blocked, '2.0,' passes
    assert not check_number_buffer("2,", ', "b": ').is_valid
    assert not check_number_buffer(".5", "}}").is_valid
    assert check_number_buffer("2.0, ", ', "b": ').is_complete
    assert check_number_buffer("1234567.89}}", "}}").is_complete
    assert check_number_buffer("-0.0375}", "}}").is_complete


def test_string_buffer_escapes_empty_and_control_chars() -> None:
    """Check empty strings, escaped quotes/slashes, hex, and raw newlines."""
    # Empty string: ' ""' followed by delimiter
    assert check_string_buffer(' ""', "}}").is_complete

    # Escaped quotes inside string stay incomplete until unescaped closing '"'
    in_progress = check_string_buffer(' "Say \\"hello\\"', "}}")
    assert in_progress.is_valid and not in_progress.is_complete
    done = check_string_buffer(' "Say \\"hello\\""}', "}}")
    assert done.is_complete and done.consumed_next == 1

    # Single-backslash invalid JSON escape '\d' is rejected; '\\d+' passes
    assert not check_string_buffer(' "\\d+"', "}}").is_valid
    assert check_string_buffer(' "\\\\d+"}', "}}").is_complete

    # Unicode escape \u00e9 passes; invalid \u00zz fails; raw newline fails
    assert check_string_buffer(' "\\u00e9"', "}}").is_complete
    assert not check_string_buffer(' "\\u00zz"', "}}").is_valid
    assert not check_string_buffer(' "line1\nline2"', "}}").is_valid


def test_literal_choices_handles_prefix_collisions() -> None:
    """Ensure prefix collisions wait for delimiter before completing."""
    fn_choices = [' "fn_add"', ' "fn_add_numbers"']
    mid = check_literal_choices(' "fn_add', fn_choices, ", ")
    assert mid.is_valid and not mid.is_complete
    assert check_literal_choices(' "fn_add"', fn_choices, ", ").is_complete

    num_enum = [" 1.0", " 1.05"]
    ambiguous = check_literal_choices(" 1.0", num_enum, "}}")
    assert ambiguous.is_valid and not ambiguous.is_complete
    resolved = check_literal_choices(" 1.0}", num_enum, "}}")
    assert resolved.is_complete and resolved.consumed_next == 1


def test_large_number_reserves_decimal_room_and_containers() -> None:
    """Prevent float deadlock at max digits and validate array/object JSON."""
    # 30 integer digits allowed, 31st blocked so '.0' still fits inside 32 cap
    thirty_digits = "9" * 30
    assert check_number_buffer(thirty_digits, "}}").is_valid
    assert not check_number_buffer(thirty_digits + "9", "}}").is_valid
    assert check_number_buffer(thirty_digits + ".0}", "}}").is_complete

    # Valid array and object containers pass; trailing comma fails
    arr_ok = check_container_buffer(' [1, "a", true]}', "[", "]", "}}")
    assert arr_ok.is_complete and arr_ok.consumed_next == 1
    assert not check_container_buffer(" [1, ]", "[", "]", "}}").is_valid

    obj_ok = check_container_buffer(' {"k": 2.0}', "{", "}", "}}")
    assert obj_ok.is_complete and obj_ok.consumed_next == 0
