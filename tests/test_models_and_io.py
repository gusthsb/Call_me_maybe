"""Unit tests for Pydantic schemas, file I/O, and CLI error handling."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.__main__ import main
from src.io_handler import (
    load_function_definitions,
    load_prompt_tests,
    save_function_calls,
)
from src.models import (
    FunctionCallOutput,
    FunctionDefinition,
    ParameterSpec,
    PromptTest,
)


def test_parameter_spec_rejects_unknown_type_and_empty_enum() -> None:
    """Reject unsupported schema types and empty enum lists."""
    with pytest.raises(ValidationError):
        ParameterSpec.model_validate({"type": "invalid_type"})

    with pytest.raises(ValidationError):
        ParameterSpec(type="string", enum=[])

    with pytest.raises(ValidationError):
        ParameterSpec(type="integer", enum=["wrong"])

    with pytest.raises(ValidationError):
        ParameterSpec(type="integer", enum=[True])


def test_function_definition_rejects_blank_names() -> None:
    """Reject empty function names and whitespace-only parameter keys."""
    with pytest.raises(ValidationError):
        FunctionDefinition(
            name="   ",
            description="bad",
            parameters={},
            returns=ParameterSpec(type="string"),
        )

    with pytest.raises(ValidationError):
        FunctionDefinition(
            name="fn_ok",
            description="bad param",
            parameters={"  ": ParameterSpec(type="string")},
            returns=ParameterSpec(type="string"),
        )


def test_prompt_test_preserves_empty_and_whitespace_prompts() -> None:
    """Allow empty string edge cases and reject non-string or extra keys."""
    empty_prompt = PromptTest(prompt="")
    assert empty_prompt.prompt == ""

    spaced = PromptTest(prompt="  Greet john  ")
    assert spaced.prompt == "  Greet john  "

    with pytest.raises(ValidationError):
        PromptTest.model_validate({"prompt": 123})

    with pytest.raises(ValidationError):
        PromptTest.model_validate({"prompt": "hi", "extra": "forbidden"})


def test_output_validation_strict_float_int_bool_and_enum() -> None:
    """Enforce float for number, non-bool int for integer, and enum rules."""
    fn_def = FunctionDefinition(
        name="fn_check",
        description="Check strict Python/JSON types.",
        parameters={
            "num": ParameterSpec(type="number"),
            "count": ParameterSpec(type="integer"),
            "active": ParameterSpec(type="boolean"),
            "mode": ParameterSpec(type="string", enum=["v1", "v2"]),
        },
        returns=ParameterSpec(type="boolean"),
    )

    valid_out = FunctionCallOutput(
        prompt="test",
        name="fn_check",
        parameters={"num": 2.0, "count": 4, "active": True, "mode": "v1"},
    )
    valid_out.validate_against_definition(fn_def)

    # Integer 2 instead of float 2.0 must fail for 'number'
    bad_float = FunctionCallOutput(
        prompt="test",
        name="fn_check",
        parameters={"num": 2, "count": 4, "active": True, "mode": "v1"},
    )
    with pytest.raises(ValueError, match="expected 'number'"):
        bad_float.validate_against_definition(fn_def)

    # Boolean True must NOT pass as an 'integer' despite isinstance(True, int)
    bad_int = FunctionCallOutput(
        prompt="test",
        name="fn_check",
        parameters={"num": 2.0, "count": True, "active": True, "mode": "v1"},
    )
    with pytest.raises(ValueError, match="expected 'integer'"):
        bad_int.validate_against_definition(fn_def)

    # Value outside enum must fail
    bad_enum = FunctionCallOutput(
        prompt="test",
        name="fn_check",
        parameters={"num": 2.0, "count": 4, "active": True, "mode": "v9"},
    )
    with pytest.raises(ValueError, match="not in allowed enum"):
        bad_enum.validate_against_definition(fn_def)


def test_io_handler_errors_and_roundtrip(tmp_path: Path) -> None:
    """Handle missing files, malformed JSON, duplicates, and nested output."""
    with pytest.raises(FileNotFoundError):
        load_function_definitions(tmp_path / "missing.json")

    malformed = tmp_path / "broken.json"
    malformed.write_text("{broken_json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_prompt_tests(malformed)

    empty_defs = tmp_path / "empty.json"
    empty_defs.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be empty"):
        load_function_definitions(empty_defs)

    dup_defs = tmp_path / "dup.json"
    dup_payload = [
        {
            "name": "fn_a",
            "description": "first",
            "parameters": {},
            "returns": {"type": "string"},
        },
        {
            "name": "fn_a",
            "description": "duplicate",
            "parameters": {},
            "returns": {"type": "string"},
        },
    ]
    dup_defs.write_text(json.dumps(dup_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate function name"):
        load_function_definitions(dup_defs)

    out_file = tmp_path / "nested" / "output" / "calls.json"
    call = FunctionCallOutput(
        prompt="Sum 1 and 2",
        name="fn_add",
        parameters={"a": 1.0, "b": 2.0},
    )
    save_function_calls([call], out_file)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == [
        {
            "prompt": "Sum 1 and 2",
            "name": "fn_add",
            "parameters": {"a": 1.0, "b": 2.0},
        }
    ]
    assert type(loaded[0]["parameters"]["a"]) is float


def test_cli_main_handles_errors_without_crashing(tmp_path: Path) -> None:
    """Ensure main() returns non-zero exit code instead of crashing."""
    exit_code = main(
        [
            "--functions_definition",
            str(tmp_path / "nonexistent.json"),
            "--input",
            str(tmp_path / "missing_input.json"),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert exit_code == 1
