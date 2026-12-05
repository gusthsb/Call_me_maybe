"""Safe JSON input loading and output writing utilities."""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionCallOutput, FunctionDefinition, PromptTest


def _read_json_list(file_path: Path, description: str) -> list[Any]:
    """Read a JSON file safely and verify its root element is a list.

    Args:
        file_path: Path to the target JSON file.
        description: Human-readable label used in error messages.

    Returns:
        Parsed Python list from the JSON file.

    Raises:
        FileNotFoundError: If the file does not exist or is not a regular file.
        OSError: If the file cannot be read due to OS/permission issues.
        ValueError: If the file contains malformed JSON or is not a JSON array.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"{description} file not found: '{file_path}'."
        )
    if not file_path.is_file():
        raise FileNotFoundError(
            f"{description} path is not a file: '{file_path}'."
        )

    try:
        with file_path.open("r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {description} ('{file_path}'): "
            f"{exc.msg} at line {exc.lineno}, column {exc.colno}."
        ) from exc
    except OSError as exc:
        raise OSError(
            f"Could not read {description} ('{file_path}'): {exc}"
        ) from exc

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON array in {description} ('{file_path}'), "
            f"got {type(data).__name__}."
        )
    return data


def load_function_definitions(file_path: Path) -> list[FunctionDefinition]:
    """Load and validate all callable function schemas from a JSON file.

    Args:
        file_path: Path to functions_definition.json.

    Returns:
        Non-empty list of validated FunctionDefinition instances.

    Raises:
        FileNotFoundError: If the definitions file is missing.
        OSError: If reading the file fails.
        ValueError: If JSON is malformed, empty, invalid, or has duplicates.
    """
    raw_items = _read_json_list(file_path, "function definitions")
    if len(raw_items) == 0:
        raise ValueError(
            f"Function definitions file '{file_path}' cannot be empty."
        )

    definitions: list[FunctionDefinition] = []
    seen_names: set[str] = set()

    for index, item in enumerate(raw_items):
        try:
            func_def = FunctionDefinition.model_validate(item)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid function definition at index {index} "
                f"in '{file_path}': {exc}"
            ) from exc

        if func_def.name in seen_names:
            raise ValueError(
                f"Duplicate function name '{func_def.name}' "
                f"in '{file_path}'."
            )
        seen_names.add(func_def.name)
        definitions.append(func_def)

    return definitions


def load_prompt_tests(file_path: Path) -> list[PromptTest]:
    """Load and validate natural-language test prompts from a JSON file.

    Args:
        file_path: Path to function_calling_tests.json.

    Returns:
        List of validated PromptTest instances in their original order.

    Raises:
        FileNotFoundError: If the prompts file is missing.
        OSError: If reading the file fails.
        ValueError: If JSON is malformed or any entry violates PromptTest.
    """
    raw_items = _read_json_list(file_path, "prompt tests")
    prompts: list[PromptTest] = []

    for index, item in enumerate(raw_items):
        try:
            prompt_test = PromptTest.model_validate(item)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid prompt entry at index {index} "
                f"in '{file_path}': {exc}"
            ) from exc
        prompts.append(prompt_test)

    return prompts


def save_function_calls(
    results: list[FunctionCallOutput], file_path: Path
) -> None:
    """Serialize validated function call outputs to a formatted JSON file.

    Automatically creates parent directories (e.g. data/output/) if missing.

    Args:
        results: Ordered list of validated FunctionCallOutput objects.
        file_path: Destination JSON file path.

    Raises:
        IsADirectoryError: If file_path points to an existing directory.
        OSError: If directory creation or file writing fails.
        ValueError: If serialization encounters non-JSON values (e.g. NaN).
    """
    if file_path.exists() and file_path.is_dir():
        raise IsADirectoryError(
            f"Output path '{file_path}' is an existing directory."
        )

    payload = [item.model_dump() for item in results]

    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as file_handle:
            json.dump(
                payload,
                file_handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file_handle.write("\n")
    except OSError as exc:
        raise OSError(
            f"Could not write output file '{file_path}': {exc}"
        ) from exc
