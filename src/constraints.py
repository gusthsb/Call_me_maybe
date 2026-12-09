"""Prefix validation rules for schema-guided JSON constrained decoding."""

import json
import re

from pydantic import BaseModel, ConfigDict

_COMPLETE_INT_RE = re.compile(r"^-?(0|[1-9][0-9]*)$")
_PARTIAL_FLOAT_RE = re.compile(
    r"^-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?$"
)
_COMPLETE_FLOAT_RE = re.compile(
    r"^-?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][+-]?[0-9]+)?$"
)
_MAX_NUMERIC_CHARS = 32
_MAX_STRING_CHARS = 512
_MAX_CONTAINER_CHARS = 512
_SIMPLE_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t"})
_HEX_ESCAPE_CHARS = frozenset("0123456789abcdefABCDEF")
_CONTAINER_ATOM_CHARS = frozenset(" 0123456789-+.eEtruefalsn,:")


class PrefixStatus(BaseModel):
    """Outcome of checking a candidate value buffer against a schema rule.

    Attributes:
        is_valid: True if the candidate buffer is syntactically allowed.
        is_complete: True if the value finished and hit the next delimiter.
        consumed_next: Characters already matched into the following literal.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_valid: bool
    is_complete: bool = False
    consumed_next: int = 0


_INVALID = PrefixStatus(is_valid=False)
_INCOMPLETE = PrefixStatus(is_valid=True, is_complete=False)


def check_integer_buffer(buffer: str, next_literal: str) -> PrefixStatus:
    """Check whether buffer is a valid JSON integer prefix or completed value.

    Args:
        buffer: Accumulated text generated for the current integer parameter.
        next_literal: Exact structural JSON text expected right after value
            (e.g. ', "b": ' or '}}').

    Returns:
        PrefixStatus describing validity and whether next_literal started.
    """
    if not buffer:
        return _INCOMPLETE

    delim = next_literal[0]
    if delim in buffer:
        delim_pos = buffer.index(delim)
        num_part = buffer[:delim_pos]
        rest = buffer[delim_pos:]
        if (
            1 <= len(num_part) <= _MAX_NUMERIC_CHARS
            and _COMPLETE_INT_RE.match(num_part) is not None
            and next_literal.startswith(rest)
        ):
            return PrefixStatus(
                is_valid=True,
                is_complete=True,
                consumed_next=len(rest),
            )
        return _INVALID

    if len(buffer) > _MAX_NUMERIC_CHARS:
        return _INVALID
    if buffer == "-" or _COMPLETE_INT_RE.match(buffer) is not None:
        return _INCOMPLETE
    return _INVALID


def check_number_buffer(buffer: str, next_literal: str) -> PrefixStatus:
    """Check whether buffer is a valid JSON float prefix or completed value.

    Enforces a decimal point (e.g. 2.0 instead of 2) so json.loads() always
    produces a float.

    Args:
        buffer: Accumulated text generated for the current float parameter.
        next_literal: Exact structural JSON text expected right after value.

    Returns:
        PrefixStatus describing validity and whether next_literal started.
    """
    if not buffer:
        return _INCOMPLETE

    delim = next_literal[0]
    if delim in buffer:
        delim_pos = buffer.index(delim)
        num_part = buffer[:delim_pos]
        rest = buffer[delim_pos:]
        if (
            3 <= len(num_part) <= _MAX_NUMERIC_CHARS
            and _COMPLETE_FLOAT_RE.match(num_part) is not None
            and next_literal.startswith(rest)
        ):
            return PrefixStatus(
                is_valid=True,
                is_complete=True,
                consumed_next=len(rest),
            )
        return _INVALID

    if len(buffer) > _MAX_NUMERIC_CHARS:
        return _INVALID
    if "." not in buffer and len(buffer) > _MAX_NUMERIC_CHARS - 2:
        return _INVALID
    if buffer[-1] in ".eE+-" and len(buffer) >= _MAX_NUMERIC_CHARS:
        return _INVALID
    if buffer.startswith(".") or buffer.startswith("-."):
        return _INVALID
    if buffer.startswith("e") or buffer.startswith("E"):
        return _INVALID
    if buffer.startswith("-e") or buffer.startswith("-E"):
        return _INVALID
    if _PARTIAL_FLOAT_RE.match(buffer) is not None:
        return _INCOMPLETE
    return _INVALID


def check_string_buffer(buffer: str, next_literal: str) -> PrefixStatus:
    """Check whether buffer is a valid JSON string literal starting with ' "'.

    Walks character-by-character enforcing RFC 8259 string rules.

    Args:
        buffer: Characters generated right after ':' (starting with ' "').
        next_literal: Exact structural JSON text expected after closing '"'.

    Returns:
        PrefixStatus describing validity and whether the string closed cleanly.
    """
    if not buffer:
        return _INCOMPLETE
    if len(buffer) == 1:
        return _INCOMPLETE if buffer == " " else _INVALID
    if not buffer.startswith(' "'):
        return _INVALID

    idx = 2
    length = len(buffer)

    while idx < length:
        ch = buffer[idx]
        if ch == '"':
            rest = buffer[idx + 1:]
            if next_literal.startswith(rest):
                return PrefixStatus(
                    is_valid=True,
                    is_complete=True,
                    consumed_next=len(rest),
                )
            return _INVALID

        if idx >= _MAX_STRING_CHARS:
            return _INVALID

        if ch == "\\":
            if idx + 1 == length:
                return _INCOMPLETE
            esc = buffer[idx + 1]
            if esc in _SIMPLE_ESCAPES:
                idx += 2
                continue
            if esc == "u":
                hex_part = buffer[idx + 2:idx + 6]
                if not all(h in _HEX_ESCAPE_CHARS for h in hex_part):
                    return _INVALID
                if len(hex_part) < 4:
                    return _INCOMPLETE
                idx += 6
                continue
            return _INVALID

        if ord(ch) < 0x20:
            return _INVALID

        idx += 1

    return _INCOMPLETE


def check_literal_choices(
    buffer: str, choices: list[str], next_literal: str
) -> PrefixStatus:
    """Check whether buffer matches a prefix or full value from fixed choices.

    Used for function name selection, JSON booleans ('true', 'false'), and
    schema enum constraints.

    Args:
        buffer: Accumulated text generated for the constrained slot.
        choices: Exact JSON-encoded strings allowed at this position.
        next_literal: Structural JSON text expected right after the choice.

    Returns:
        PrefixStatus indicating validity and completion state.
    """
    if not buffer:
        return _INCOMPLETE

    has_longer_prefix = any(
        len(choice) > len(buffer) and choice.startswith(buffer)
        for choice in choices
    )

    for choice in choices:
        if buffer == choice and not has_longer_prefix:
            return PrefixStatus(
                is_valid=True,
                is_complete=True,
                consumed_next=0,
            )
        full_target = choice + next_literal
        if (
            len(choice) < len(buffer) <= len(full_target)
            and full_target.startswith(buffer)
        ):
            return PrefixStatus(
                is_valid=True,
                is_complete=True,
                consumed_next=len(buffer) - len(choice),
            )

    if has_longer_prefix or buffer in choices:
        return _INCOMPLETE
    return _INVALID


def check_container_buffer(
    buffer: str, open_ch: str, close_ch: str, next_literal: str
) -> PrefixStatus:
    """Check whether buffer is a valid JSON array or object literal.

    Args:
        buffer: Characters generated right after ':' (starting with ' ['/' {').
        open_ch: Expected opening bracket ('[' or '{').
        close_ch: Expected matching closing bracket (']' or '}').
        next_literal: Structural JSON text expected after closing bracket.

    Returns:
        PrefixStatus indicating validity and completion state.
    """
    if not buffer:
        return _INCOMPLETE
    if len(buffer) == 1:
        return _INCOMPLETE if buffer == " " else _INVALID
    if not buffer.startswith(" " + open_ch):
        return _INVALID

    stack: list[str] = [close_ch]
    in_string = False
    idx = 2
    length = len(buffer)

    while idx < length:
        ch = buffer[idx]
        if not stack:
            rest = buffer[idx:]
            if next_literal.startswith(rest):
                return PrefixStatus(
                    is_valid=True,
                    is_complete=True,
                    consumed_next=len(rest),
                )
            return _INVALID

        if in_string:
            if ch == '"':
                in_string = False
                idx += 1
                continue
            if ch == "\\":
                if idx + 1 == length:
                    return _INCOMPLETE
                esc = buffer[idx + 1]
                if esc in _SIMPLE_ESCAPES:
                    idx += 2
                    continue
                if esc == "u":
                    hex_part = buffer[idx + 2:idx + 6]
                    if not all(h in _HEX_ESCAPE_CHARS for h in hex_part):
                        return _INVALID
                    if len(hex_part) < 4:
                        return _INCOMPLETE
                    idx += 6
                    continue
                return _INVALID
            if ord(ch) < 0x20 or idx >= _MAX_CONTAINER_CHARS:
                return _INVALID
            idx += 1
            continue

        if ch in ("]", "}"):
            if stack[-1] != ch:
                return _INVALID
            stack.pop()
            idx += 1
            if not stack:
                try:
                    parsed = json.loads(buffer[1:idx])
                except json.JSONDecodeError:
                    return _INVALID
                expected_type = list if open_ch == "[" else dict
                if not isinstance(parsed, expected_type):
                    return _INVALID
            continue

        if idx >= _MAX_CONTAINER_CHARS:
            return _INVALID
        if ch == '"':
            in_string = True
        elif ch == "[":
            stack.append("]")
        elif ch == "{":
            stack.append("}")
        elif ch not in _CONTAINER_ATOM_CHARS:
            return _INVALID
        idx += 1

    if not stack:
        return PrefixStatus(is_valid=True, is_complete=True, consumed_next=0)
    return _INCOMPLETE
