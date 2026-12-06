"""Prefix validation rules for schema-guided JSON constrained decoding."""

import re

from pydantic import BaseModel, ConfigDict

_COMPLETE_INT_RE = re.compile(r"^-?(0|[1-9][0-9]*)$")
_PARTIAL_FLOAT_RE = re.compile(
    r"^-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?$"
)
_COMPLETE_FLOAT_RE = re.compile(
    r"^-?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][+-]?[0-9]+)?$"
)
_MAX_NUMERIC_CHARS = 24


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
    produces a Python float as required by the evaluation specification.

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
    if buffer.startswith(".") or buffer.startswith("-."):
        return _INVALID
    if buffer.startswith("e") or buffer.startswith("E"):
        return _INVALID
    if buffer.startswith("-e") or buffer.startswith("-E"):
        return _INVALID
    if _PARTIAL_FLOAT_RE.match(buffer) is not None:
        return _INCOMPLETE
    return _INVALID
