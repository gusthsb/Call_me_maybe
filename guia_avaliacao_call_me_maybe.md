# Guia Completo de Defesa — Call Me Maybe (42)

## 1. O Objetivo do Projeto (Em 30 Segundos)

Modelos de linguagem (LLMs) são treinados para conversar em texto livre, não para conversar com sistemas de computador. Se você perguntar *"What is the sum of 40 and 2?"*, uma LLM comum responde *"The sum is 42"*.

O objetivo do **Call Me Maybe** é construir um motor de **Function Calling** usando um modelo pequeno de **600 milhões de parâmetros (`Qwen/Qwen3-0.6B`)** que:
1. **Não calcula a resposta final (`42`)**, e sim traduz o pedido humano em uma **instrução estruturada em JSON** dizendo *qual função chamar* (`"fn_add_numbers"`) e *com quais argumentos tipados* (`{"a": 40.0, "b": 2.0}`).
2. Usa **Constrained Decoding (Decodificação Restrita)** para garantir **100% de JSON sintaticamente válido e fiel ao schema** — mesmo num modelo `0.6B` que erraria ~70% das vezes se dependesse apenas de *prompting*.

> [!IMPORTANT]
> **Frase-chave para abrir a avaliação:**
> *"Nosso projeto separa Semântica de Estrutura: a LLM (`Qwen3-0.6B`) usa as probabilidades dela para decidir o sentido (qual ferramenta escolher e qual valor extrair), enquanto o nosso motor de Constrained Decoding mascara com $-\infty$ qualquer token inválido antes do `argmax`, tornando matematicamente impossível gerar JSON quebrado ou tipos errados."*

---

## 2. Arquitetura Completa e Fluxo de Dados

```mermaid
flowchart LR
    A["functions_definition.json (Catálogo)"] --> C["io_handler.py + models.py (Validação Pydantic)"]
    B["function_calling_tests.json (Prompts)"] --> C
    C --> D["build_prompt() (ChatML Qwen3)"]
    V["vocab.json (151.643 tokens BPE)"] --> E["vocab.py + TokenFilterCache"]
    D --> F["ConstrainedDecoder (Loop Token a Token)"]
    E --> F
    F <-->|"input_ids -> 151.936 logits"| G["Small_LLM_Model (llm_sdk)"]
    F <-->|"Valida prefixo (string, float, int, bool, enum)"| H["constraints.py"]
    F --> I["FunctionCallOutput (Fiscal Final Pydantic)"]
    I --> J["data/output/function_calls.json"]
```

### Passo a Passo de Uma Chamada (`generate_call`)

```mermaid
sequenceDiagram
    participant Main as __main__.py
    participant Dec as ConstrainedDecoder
    participant Con as constraints.py
    participant LLM as Small_LLM_Model

    Main->>Dec: generate_call(prompt, functions)
    Dec->>Dec: Monta prompt ChatML + '{"name":'
    loop Slot 1: Escolha do Nome da Função
        Dec->>Con: Quais tokens continuam um nome válido?
        Con-->>Dec: Lista de allowed_ids
        Dec->>LLM: get_logits_from_input_ids(current_ids)
        LLM-->>Dec: Vetor de 151.936 logits
        Dec->>Dec: Máscara -inf nos inválidos + np.argmax
    end
    Dec->>Dec: Injeta esqueleto fixo ', "parameters": {"a": '
    loop Slots 2..N: Valor de Cada Parâmetro
        Dec->>Con: Filtra por tipo (number/integer/string/boolean/enum)
        Con-->>Dec: allowed_ids + PrefixStatus (is_complete?)
        Dec->>LLM: get_logits_from_input_ids(current_ids)
        Dec->>Dec: Máscara -inf + np.argmax até fechar delimitador
    end
    Dec->>Main: FunctionCallOutput validado contra schema
```

---

## 3. Mapa dos Arquivos (O que responder quando abrirem cada um)

| Arquivo | Responsabilidade Principal | Destaques Técnicos para Mostrar |
| :--- | :--- | :--- |
| [__main__.py](file:///home/gustavo/Call_me_maybe/src/__main__.py#L19-L126) | Entrada CLI (`python -m src`), leitura de flags e tratamento global de exceções. | Valida os arquivos JSON **antes** de carregar a LLM (falha rápido em 0.01s se o input estiver quebrado) e captura qualquer exceção sem dar *crash*. |
| [models.py](file:///home/gustavo/Call_me_maybe/src/models.py#L20-L208) | Todas as classes de dados/validação usando **Pydantic v2** (`BaseModel`). | `ConfigDict(extra="forbid", strict=True)` preserva `2.0` (`float`) vs `4` (`int`); bloqueia `bool` disfarçado de `int` (`not isinstance(val, bool)`) e valida `enum`. |
| [io_handler.py](file:///home/gustavo/Call_me_maybe/src/io_handler.py#L12-L167) | Leitura e escrita segura de JSON com `with` (*context managers*). | Reporta linha/coluna exata em JSON corrompido, barra funções duplicadas/vazias e cria `data/output/` automaticamente (`mkdir(parents=True)`). |
| [vocab.py](file:///home/gustavo/Call_me_maybe/src/vocab.py#L9-L121) | Carrega o `vocab.json` e reverte a codificação **Byte-Level BPE**. | Converte os 256 símbolos BPE de volta para bytes UTF-8 reais (`'Ġ"'` $\rightarrow$ `' "'`, `'Ċ'` $\rightarrow$ `'\n'`, `'Ã£'` $\rightarrow$ `'ã'`) e descarta fragmentos UTF-8 incompletos. |
| [constraints.py](file:///home/gustavo/Call_me_maybe/src/constraints.py#L20-L333) | Gramática e validadores de prefixo para cada tipo do JSON Schema. | `check_number_buffer` obriga ponto decimal (`2.0`); `check_string_buffer` segue a RFC 8259 (pula `\"` e `\\` com `idx += 2`, bloqueia `\d` inválido forçando `\\d`). |
| [decoder.py](file:///home/gustavo/Call_me_maybe/src/decoder.py#L41-L459) | Prompt ChatML, cache de tokens (`TokenFilterCache`) e loop de máscara `-np.inf`. | Desativa `<think>` lento do Qwen3 com `<think>\n\n</think>\n`, pula chamada à GPU quando `len(allowed_ids) == 1` e aplica máscara `-np.inf` com `numpy`. |

---

## 4. Os 5 Conceitos que os Avaliadores Mais Perguntam

### Pergunta 1: *"Por que não basta só pedir no prompt para a IA responder em JSON?"*
- Modelos pequenos (`0.6B`) têm capacidade limitada e frequentemente adicionam texto educado (*"Sure! Here is the JSON..."*), esquecem de escapar barras `\` em caminhos Windows/Regex, colocam `2` inteiro em vez de `2.0` float, ou inventam nomes de argumentos.
- Com **Constrained Decoding**, antes de escolher cada token, trocamos o logit de todos os tokens que quebrariam o JSON ou o schema para $-\infty$ (`-np.inf`). Assim, **100%** das saídas são garantidamente parseáveis por `json.loads()` e fiéis ao schema.

### Pergunta 2: *"Como você sabe qual texto cada ID numérico do modelo representa?"*
- Chamamos `model.get_path_to_vocab_file()` do `llm_sdk`, que entrega o `vocab.json` (`151.643` tokens).
- O Qwen usa **Byte-Level BPE**, onde bytes invisíveis/espaços foram deslocados acima do código Unicode `256` (por exemplo, espaço = byte `32` $\rightarrow$ `'Ġ'`, quebra de linha = byte `10` $\rightarrow$ `'Ċ'`).
- Em [vocab.py](file:///home/gustavo/Call_me_maybe/src/vocab.py#L9-L56), revertemos essa tabela de 256 bytes e fazemos `.decode("utf-8")` uma única vez na inicialização.

### Pergunta 3: *"Por que o `vocab.json` tem 151.643 itens, mas `get_logits_from_input_ids` devolve 151.936 números?"*
- Além dos `151.643` tokens normais do `vocab.json`, existem `26` tokens especiais de controle (`<|im_start|>`, `<|im_end|>`, `<think>`, etc.) mais linhas extras de *padding* na matriz da rede neural para alinhar a memória em múltiplos de 128/256 na GPU (`151.936`).
- Como criamos nosso vetor `masked = np.full(logits.shape, -np.inf)` com o tamanho exato de `logits` (`151.936`) e só copiamos notas de IDs válidos do `vocab.json`, todos os tokens especiais e de *padding* ficam automaticamente bloqueados com $-\infty$.

### Pergunta 4: *"Como você garantiu que o programa rode rápido (< 5 minutos) sem testar 151 mil tokens em Python a cada passo?"*
Duas otimizações puras de estrutura de dados (sem usar bibliotecas proibidas):
1. **`TokenFilterCache` ([decoder.py](file:///home/gustavo/Call_me_maybe/src/decoder.py#L86-L147))**: Na largada, pré-separamos os tokens em gavetas (`numeric_tokens` tem só ~2.500 tokens em vez de 151.643; `plain_string_ids` libera ~145 mil tokens normais de string de uma vez só no `numpy`, testando `check_string_buffer` apenas nos ~1.500 tokens que contêm `"` ou `\`; `by_first_char` indexa pela 1ª letra).
2. **Injeção de Esqueleto Fixo + Fast-Forward ([decoder.py](file:///home/gustavo/Call_me_maybe/src/decoder.py#L226-L227))**: Chaves fixas (`"parameters": {"a":`) são injetadas direto pelo schema, e quando só sobra **1 único token válido** (`len(allowed_ids) == 1`), retornamos ele na hora sem gastar uma passagem pela rede neural!

### Pergunta 5: *"Por que `number` precisa virar `2.0` e `integer` precisa virar `4`? E qual o cuidado com `bool` em Python?"*
- Em Python, `json.loads("2")` cria um `int`, enquanto `json.loads("2.0")` cria um `float`. Nosso `check_number_buffer` bloqueia a vírgula `,` ou `}` enquanto o número não tiver ponto decimal seguido de dígito (`_COMPLETE_FLOAT_RE`), garantindo `float` real.
- Além disso, em Python `bool` é subclasse de `int` (`isinstance(True, int) == True`!). Por isso, em [models.py](file:///home/gustavo/Call_me_maybe/src/models.py#L182), validamos inteiros com `isinstance(val, int) and not isinstance(val, bool)`.

---

## 5. Possíveis Modificações ao Vivo na Defesa (Capítulo VIII)

O Subject avisa que o avaliador pode pedir uma pequena alteração de código na hora para testar seu domínio. Aqui estão as 3 mais prováveis e onde mexer em 1 minuto:

1. ***"Adicione uma flag `--model` na CLI para escolher o nome do modelo"***:
   - Em [__main__.py](file:///home/gustavo/Call_me_maybe/src/__main__.py#L24-L32): adicione `model_name: str = Field(default="Qwen/Qwen3-0.6B")` em `CLIConfig`, um `parser.add_argument("--model", dest="model_name", default="Qwen/Qwen3-0.6B")` em `parse_args`, e passe `ConstrainedDecoder.from_model_name(config.model_name)` na linha 95! *(O `from_model_name` já aceita `model_name`!)*.
2. ***"Mostre na tela quantos tokens/passos foram gerados ou imprima o JSON bruto de cada chamada"***:
   - Em [__main__.py](file:///home/gustavo/Call_me_maybe/src/__main__.py#L101-L105), ajuste o `print(...)` dentro do `for idx, item in enumerate(prompts, start=1):`.
3. ***"Adicione um campo novo (ex: `execution_time_ms`) em cada objeto do JSON de saída"***:
   - Em [models.py](file:///home/gustavo/Call_me_maybe/src/models.py#L129-L132): adicione o atributo `execution_time_ms: float` em `FunctionCallOutput`, meça com `time.perf_counter()` em torno do `generate_call` e passe ao instanciar `FunctionCallOutput`.

---

## 6. Comandos Prontos para o Dia da Avaliação

> [!TIP]
> Antes do `git push` final, confira sempre com `git status` se não há arquivos pendentes e se `data/output/` não está rastreada (`git ls-files data` deve listar apenas os 2 arquivos de `data/input/`).

```bash
# 1. Sincronizar ambiente (o primeiro comando da régua)
uv sync

# 2. Rodar linters obrigatórios e estritos
make lint
make lint-strict

# 3. Demonstrar a suíte de testes unitários (13 testes, incluindo prova do -inf)
uv run pytest -v

# 4. Rodar o projeto padrão (cria data/output/function_calls.json)
uv run python -m src

# 5. Demonstrar o debugger caso peçam (b 89 -> c -> p config -> q)
make debug
```
