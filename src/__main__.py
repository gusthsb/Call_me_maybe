"""CLI entrypoint for Call Me Maybe function calling tool."""

import argparse
import sys
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.decoder import ConstrainedDecoder
from src.io_handler import (
    load_function_definitions,
    load_prompt_tests,
    save_function_calls,
)
from src.models import FunctionCallOutput


class CLIConfig(BaseModel):
    """Validated CLI configuration paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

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
        start_time = time.perf_counter()
        config = parse_args(argv)

        functions = load_function_definitions(config.functions_definition)
        prompts = load_prompt_tests(config.input_file)

        results: list[FunctionCallOutput] = []
        if prompts:
            print("Loading LLM and vocabulary...", flush=True)
            decoder = ConstrainedDecoder.from_model_name()

            total = len(prompts)
            for idx, item in enumerate(prompts, start=1):
                call = decoder.generate_call(item.prompt, functions)
                results.append(call)
                print(
                    f"[{idx}/{total}] {item.prompt!r} -> "
                    f"{call.name}({call.parameters})",
                    flush=True,
                )

        save_function_calls(results, config.output_file)
        elapsed = time.perf_counter() - start_time
        print(
            f"Saved {len(results)} function call(s) to "
            f"'{config.output_file}' in {elapsed:.2f}s.",
            flush=True,
        )
        return 0
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
