"""Unit tests for ConstrainedDecoder proving -inf logit masking works."""

from unittest.mock import MagicMock

import numpy as np
from llm_sdk import Small_LLM_Model

from src.decoder import ConstrainedDecoder, TokenFilterCache, build_prompt
from src.models import FunctionDefinition, ParameterSpec
from src.vocab import Vocabulary


def test_build_prompt_contains_tools_and_chatml_tags() -> None:
    """Verify prompt includes tool definitions and Qwen3 ChatML structure."""
    fn = FunctionDefinition(
        name="fn_greet",
        description="Greet someone.",
        parameters={"name": ParameterSpec(type="string")},
        returns=ParameterSpec(type="string"),
    )
    prompt = build_prompt([fn], "Greet Alice")
    assert "<|im_start|>system" in prompt
    assert '"name": "fn_greet"' in prompt
    assert "Greet Alice" in prompt
    assert "<think>\n\n</think>\n" in prompt


def test_constrained_decoder_blocks_invalid_high_logit_tokens() -> None:
    """Prove -inf masking overrides high-logit prose and non-float numbers.

    Sets raw logits for invalid prose ('Sure!') and premature integer closing
    (',') to +999.0 while valid schema tokens have much lower scores, proving
    that constrained decoding strictly enforces valid JSON and schema types.
    """
    id_to_text = {
        0: "Sure! The answer is 5",  # Invalid prose (given +999.0 logit!)
        1: ' "fn_add"',              # Valid function choice
        2: "2",                      # Digit '2'
        3: ",",                      # Premature comma (+500.0 before '.')
        4: ".",                      # Decimal point
        5: "0",                      # Decimal digit '0'
        6: "}}",                     # Closing braces
    }
    vocab = Vocabulary(id_to_text=id_to_text, raw_vocab_size=len(id_to_text))
    cache = TokenFilterCache.from_vocabulary(vocab)

    mock_llm = MagicMock(spec=Small_LLM_Model)
    mock_llm.encode.return_value = np.array([[10, 11]])

    # Sequence of raw logits returned at each LLM call:
    # Even though token 0 ('Sure!') always has +999.0 and ',' has +500.0 on the
    # step right after '2', -inf masking must reject them!
    logits_per_step = [
        # Step 1 (after '2'): ',' has +500, '.' has +5 -> '.' MUST win!
        [999.0, 0.0, 1.0, 500.0, 5.0, 0.0, 0.0],
        # Step 2 (after '2.'): '0' has +8 -> '0' wins!
        [999.0, 0.0, 1.0, 500.0, 0.0, 8.0, 0.0],
        # Step 3 (after '2.0'): '}}' has +9 -> completes '2.0}}'!
        [999.0, 0.0, 1.0, 0.0, 0.0, 2.0, 9.0],
    ]
    # Note: Before '2', allowed tokens for first char of float are '2' (id 2),
    # so if >1 numeric tokens are valid ('2', '0'), let's prepend step 0:
    logits_per_step.insert(
        0,
        # Step 0 (start of number): 'Sure!' has +999, '2' has +10 -> '2' wins!
        [999.0, 0.0, 10.0, 500.0, 0.0, 2.0, 500.0],
    )
    mock_llm.get_logits_from_input_ids.side_effect = logits_per_step

    decoder = ConstrainedDecoder(model=mock_llm, vocab=vocab, cache=cache)
    fn_add = FunctionDefinition(
        name="fn_add",
        description="Double a number.",
        parameters={"a": ParameterSpec(type="number")},
        returns=ParameterSpec(type="number"),
    )

    result = decoder.generate_call("Double 2", [fn_add])
    assert result.name == "fn_add"
    assert result.parameters == {"a": 2.0}
    assert type(result.parameters["a"]) is float
