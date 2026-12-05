"""CLI entrypoint for Call Me Maybe function calling tool."""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel, Field


class CLIConfig(BaseModel):
    """Validated CLI configuration paths."""

    functions_definition: Path = Field(
        default=Path("data/input/functions_definition.json")
    )
    input_file: Path = Field(
        default=Path("data/input/function_calling_tests.json")
    )
    output_file: Path = Field(
        default=Path("data/output/function_calls.json")
    )


def parse_args(argv: list[str] | None = None) -> CLIConfig:
    """Parse command-line arguments into a validated CLIConfig instance.

    Args:
        argv: Optional argument list; defaults to sys.argv[1:].

    Returns:
        Validated CLIConfig object containing input and output paths.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural language prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="Path to the functions definition JSON file.",
    )
    parser.add_argument(
        "--input",
        dest="input_file",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="Path to the input test prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        dest="output_file",
        type=Path,
        default=Path("data/output/function_calls.json"),
        help="Path to the output function calls JSON file.",
    )
    parsed = parser.parse_args(argv)
    return CLIConfig(
        functions_definition=parsed.functions_definition,
        input_file=parsed.input_file,
        output_file=parsed.output_file,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the main function calling pipeline.

    Args:
        argv: Optional list of CLI arguments.

    Returns:
        Process exit code (0 on success, non-zero on error).
    """
    try:
        config = parse_args(argv)
        print(
            f"Configured with:\n"
            f"  functions_definition: {config.functions_definition}\n"
            f"  input:                {config.input_file}\n"
            f"  output:               {config.output_file}"
        )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
