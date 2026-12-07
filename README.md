*This project has been created as part of the 42 curriculum by gustde-s.*

# Call Me Maybe — Introduction to Function Calling in LLMs

## Description

**Call Me Maybe** is a deterministic function-calling engine for Small Language Models (`Qwen/Qwen3-0.6B`) built around **schema-aware constrained decoding**.

Rather than answering natural-language prompts in free-form prose or relying on fragile prompt engineering alone, this system translates natural-language requests (such as *"What is the sum of 2 and 3?"*) into 100% syntactically valid, schema-compliant JSON function calls:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

At every autoregressive generation step, invalid vocabulary tokens—those that would break RFC 8259 JSON syntax or violate the target function's parameter schema—have their logits masked to $-\infty$ (`-np.inf`) prior to token selection.

---

## Instructions

### Prerequisites
- **Python** `>= 3.10`
- **uv** package manager

### Installation
```bash
uv sync
# or via Makefile:
make install
```

### Execution
Run with default paths (`data/input/functions_definition.json`, `data/input/function_calling_tests.json`, and `data/output/function_calls.json`):
```bash
uv run python -m src
# or:
make run
```

Run with custom file paths:
```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

### Makefile Targets
- `make install` — Synchronize virtual environment and dependencies via `uv sync`.
- `make run` — Run the main function-calling pipeline.
- `make debug` — Launch the program under Python's interactive debugger (`pdb`).
- `make test` — Execute the `pytest` unit test suite.
- `make lint` — Run `flake8` and `mypy` with all mandatory flags.
- `make lint-strict` — Run `flake8` and `mypy --strict`.
- `make clean` — Remove `__pycache__`, `.mypy_cache`, and `.pytest_cache` artifacts.

---

## Example Usage

Given `data/input/functions_definition.json` containing `fn_add_numbers` and `fn_reverse_string`, and `data/input/function_calling_tests.json`:
```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Reverse the string 'hello'"}
]
```

Running:
```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

Produces `data/output/function_calls.json`:
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {
      "s": "hello"
    }
  }
]
```

---

## Algorithm Explanation

Our constrained decoding pipeline guarantees both **syntactic JSON validity** and **semantic schema compliance** through five stages:

1. **Byte-Level BPE Vocabulary Decoding (`src/vocab.py`)**:
   Using `Small_LLM_Model.get_path_to_vocab_file()`, we load `vocab.json` (`151,643` entries in `Qwen3-0.6B`) and invert the 256-entry GPT-2/Qwen Byte-Level BPE table (for example, `'Ġ'` $\rightarrow$ byte `32` space `' '`, `'Ċ'` $\rightarrow$ byte `10` newline `'\n'`). Incomplete multi-byte UTF-8 fragments are safely filtered out.
2. **Startup Token Pre-Indexing (`TokenFilterCache` in `src/decoder.py`)**:
   Instead of scanning all 151k tokens in Python on every step, tokens are categorized once at startup into:
   - `plain_string_ids`: printable tokens without `"` or `\` (valid anywhere inside a plain JSON string body);
   - `quote_or_slash_tokens`: tokens containing `"` or `\` requiring escape/closing inspection;
   - `numeric_tokens`: tokens starting with `[-+0-9.eE,}]` (~2.5k tokens instead of 151k);
   - `by_first_char`: tokens indexed by initial character for instant prefix matching on literal choices.
3. **Deterministic Skeleton Injection & Slot-by-Slot Decoding**:
   Fixed JSON syntax (`{"name":`, `, "parameters": {`, parameter keys `"a":`, and closing braces `}}`) is injected deterministically in exact schema order. The LLM is queried only where semantic decisions exist:
   - **Slot 1 (Function Name)**: Constrained via `check_literal_choices` to the exact set of function names defined in `functions_definition.json`.
   - **Slot 2..N (Arguments)**: Each parameter is decoded using the prefix validator matching its `ParameterSpec` (`check_number_buffer`, `check_integer_buffer`, `check_string_buffer`, or `check_literal_choices` for `boolean` and `enum`).
4. **Logit Masking with $-\infty$ (`_pick_masked_token`)**:
   For each generation step:
   - If only **1 valid token** exists (`len(allowed_ids) == 1`), it is selected immediately without a redundant forward pass.
   - Otherwise, we obtain raw scores via `model.get_logits_from_input_ids(input_ids)`, initialize a NumPy array of `-np.inf` matching `logits.shape` (`151,936`), copy scores exclusively at `valid_ids`, and select `int(np.argmax(masked))`.
5. **Post-Generation Pydantic Verification (`src/models.py`)**:
   The assembled JSON string is parsed with `json.loads` and verified against `FunctionCallOutput.validate_against_definition`, confirming exact keys, finite Python `float` values for `"number"`, non-boolean `int` values for `"integer"`, and `enum` membership.

---

## Design Decisions

- **Pydantic Everywhere**: Every class in the project (`CLIConfig`, `ParameterSpec`, `FunctionDefinition`, `PromptTest`, `FunctionCallOutput`, `Vocabulary`, `PrefixStatus`, `TokenFilterCache`, `ConstrainedDecoder`) inherits from `pydantic.BaseModel`, utilizing `ConfigDict(extra="forbid", strict=True)` where appropriate to prevent silent type coercion between `int`, `float`, and `bool`.
- **Disabling Chain-of-Thought Overhead in Qwen3**: `Qwen/Qwen3-0.6B` uses ChatML tags with a `<think>...</think>` reasoning block by default. Pre-filling an empty `<think>\n\n</think>\n` block follows Qwen3's `enable_thinking=False` convention, directing probability mass straight into the JSON tool call and cutting latency dramatically.
- **Zero Heuristics**: Function selection and argument values come strictly from LLM logit probabilities under grammar constraints, with no keyword matching or hardcoded prompt rules.

---

## Performance Analysis

- **Accuracy**:
  - **Function selection**: `100%` (`22/22` across both public and private unseen test suites).
  - **End-to-end execution match**: `100.0%` (`11/11`) on the public suite and `100.0%` (`11/11`) on the private suite (`22/22` combined), exceeding the `90%+` requirement.
- **JSON Reliability**: `100%` valid, parseable, schema-compliant JSON across all test cases and adversarial mock-logit tests.
- **Speed**: Processes the full test suite in **~5 seconds on GPU (CUDA)** and **~40 seconds on CPU**, well within the 5-minute (`300s`) limit thanks to `TokenFilterCache` and single-token fast-forwarding.

---

## Challenges Faced

1. **BPE Space-Quote Token Merging (`' "/'`)**:
   Initially, pre-forcing `' "'` (token `330`) before string generation caused Unix file paths like `"/home/user/data.json"` to lose their leading `'/'`, because Qwen's BPE tokenizer merges space + quote + slash into a single token `' "/'` (token `3521`). Starting string slots right after `':'` and validating the `' "'` prefix inside `check_string_buffer` restored native BPE tokenization and fixed leading-slash extraction.
2. **Vocabulary Size vs. Logits Tensor Dimension**:
   `vocab.json` contains `151,643` tokens, whereas `get_logits_from_input_ids()` returns `151,936` logits (accounting for special tokens like `<|im_end|>` and GPU alignment padding). Dynamically sizing the `-np.inf` mask to `logits.shape` automatically masks out special stop tokens and padding indices.
3. **Strict `float` (`2.0`) vs. `int` (`2`) Distinction in JSON**:
   Python's `json.loads("2")` produces `int`, which fails strict `isinstance(x, float)` checks on `"number"` parameters. `check_number_buffer` blocks closing delimiters (`,` or `}`) until at least one decimal digit follows `.`, guaranteeing outputs like `2.0`.
4. **CUDA Initialization Without `accelerate`**:
   `llm_sdk` passes `device_map="auto"` when `device == "cuda"`, which raises a `ValueError` if `accelerate` is not installed. Passing the public parameter `device="cuda:0"` (with automatic fallback to `device="cpu"`) loads the model cleanly onto NVIDIA GPUs using only the packages provided in `llm_sdk`.

---

## Testing Strategy

- **Unit Tests (`tests/`)**: 12 `pytest` tests verifying:
  - Schema validation, malformed JSON, missing files, duplicate function names, and non-crashing CLI exit codes (`test_models_and_io.py`).
  - Byte-Level BPE decoding and prefix validators for empty strings, escaped quotes `\"`, Windows/regex backslashes `\\`, negative/large numbers, and prefix collisions (`test_vocab_and_constraints.py`).
  - Adversarial logit-masking proof (`test_decoder.py`), feeding `+999.0` logits for free-form prose (`"Sure!"`) and `+500.0` for premature integer termination (`"2,"`) to prove `-np.inf` masking enforces valid JSON floats (`2.0`).
- **Integration & Grading Validation**: End-to-end runs verified against both public and private function sets, alongside `flake8` and `mypy --strict`.

---

## Resources

- [RFC 8259 — The JavaScript Object Notation (JSON) Data Interchange Format](https://datatracker.ietf.org/doc/html/rfc8259)
- Willard, B. T., & Louf, R. (2023). *Efficient Guided Generation for Large Language Models* ([arXiv:2307.09702](https://arxiv.org/abs/2307.09702))
- Radford, A., et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2 Byte-Level BPE specification)
- [Qwen3 Technical Report & ChatML Documentation](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/)

### AI Usage Disclosure
An AI coding assistant was used during development as an interactive tutor and pair-programming partner for:
- Explaining core theoretical concepts (Byte-Level BPE byte-to-unicode mapping, autoregressive logit masking, and strict Pydantic v2 validation).
- Co-designing modular prefix validators (`src/constraints.py`) and vocabulary caching (`TokenFilterCache`), reviewed line-by-line by the author.
- Designing unit test edge cases (`pytest`) and structuring documentation.
All code, architectural choices, and edge-case behaviors were inspected, tested, and validated step-by-line.
