"""Constrained decoding engine and prompt builder for LLM function calling."""

import json

from src.models import FunctionDefinition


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
