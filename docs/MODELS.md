# Model & Reasoning Reference

Complete model alias tables for all supported engines.

> Back to [README](../README.md)

---

## Claude

Aliases are resolved by the Claude Code CLI itself (`claude --model <alias>`), so they
move to the newest model of each family as the CLI updates. Pin a full model ID
(`model: claude-opus-5-6`) to stay on one version; Maestro accepts any `claude-*` ID
without a warning.

| Alias | Resolves to (Anthropic API, Dec 2026) | Best For | Cost |
|-------|----------------------------------------|----------|------|
| `haiku` | Haiku 5.5 *(Haiku 4.5 on Bedrock / Vertex / Foundry)* | Simple tasks, quick checks, sub-tasks | $ |
| `sonnet` | Sonnet 5.6 | Daily coding, implementation, reviews | $$ |
| `opus` / `best` | Opus 5.6 | Complex reasoning, architecture, long-horizon agentic | $$$ |
| `fable` | Fable 5.2 | The hardest, longest-running tasks | $$$$ |
| `opusplan` | Opus 5.6 to plan, Sonnet 5.6 to execute | Plan-heavy work | $$-$$$ |
| `default` | Your account's default (Opus 5.6 on most plans) | -- | varies |

`opus[1m]`, `sonnet[1m]` and `opusplan[1m]` are accepted too; they only change anything
when the alias resolves to an older model (Sonnet 4.6), since the current models already
have a 1M context window.

**Pricing per million tokens** (Anthropic API, Dec 2026; Claude Code reports
`total_cost_usd` itself, so this table is the fallback estimate and what
`maestro estimate` uses):

| Model | Full ID | Input | Cache hit | Output |
|-------|---------|-------|-----------|--------|
| Fable 5.2 | `claude-fable-5-2` | $8.00 | $0.20 | $40.00 |
| Opus 5.6 / 5.5 | `claude-opus-5-6` / `claude-opus-5-5` | $4.00 | $0.20 | $20.00 |
| Opus 5 / 4.8 / 4.7 / 4.6 | `claude-opus-5`, `claude-opus-4-8`, ... | $5.00 | $0.50 | $25.00 |
| Sonnet 5.6 / 5.5 | `claude-sonnet-5-6` / `claude-sonnet-5-5` | $2.00 | $0.10 | $10.00 |
| Sonnet 4.6 | `claude-sonnet-4-6` | $3.00 | $0.30 | $15.00 |
| Haiku 5.5 (prompt <= 100K tokens) | `claude-haiku-5-5` | $0.10 | $0.01 | $0.50 |
| Haiku 5.5 (prompt > 100K tokens) | `claude-haiku-5-5` | $0.50 | $0.05 | $2.50 |
| Haiku 4.5 | `claude-haiku-4-5` | $1.00 | $0.10 | $5.00 |

The table prices Haiku 5.5 at the <= 100K tier. Sonnet 4.5 retired on 2026-11-30 and Opus
4.5 retires on 2027-01-22. Sonnet 4.6 left the Claude Code model list for Pro, Max and Ultra
on 2026-12-17 (still reachable as `claude-sonnet-4-6`).

**Reasoning effort**: `low`, `medium`, `high`, `xhigh`, `max`.

| Model | Levels | Default |
|-------|--------|---------|
| Fable 5.2, Opus 5.5+, Sonnet 5.5+, Haiku 5.5 | all five | `medium` |
| Opus 4.7 | all five | `xhigh` |
| Opus 4.8, Opus 5, Sonnet 5 | all five | `high` |
| Opus 4.6, Sonnet 4.6 | no `xhigh` (runs as `high`) | `high` |
| Haiku 4.5 | none | -- |

The current models default to `medium`, so set `reasoning_effort` explicitly where depth
matters: `high` or `xhigh` for hard coding and agentic work, `max` only where evals show
headroom. Thinking is adaptive and cannot be turned off on the 5.5/5.6 models.

Mechanism: `CLAUDE_CODE_EFFORT_LEVEL=<level>` env var (injected automatically by Maestro).

---

## Codex

OpenAI's current Codex models are the GPT-6 family. The family aliases point at the newest
model of each family; pin the full `gpt-...` ID to stay on one version.

| Alias | Full Name | Best For | Cost |
|-------|-----------|----------|------|
| `astra` | `gpt-6.3-astra` | Hardest code, app and research work | $$$$ |
| `sol` | `gpt-6.2-sol` | Everyday coding, writing, multi-source work | $$ |
| `terra` | `gpt-6.1-terra` | Fast, efficient work *(needs Codex CLI >= 0.159.0)* | $ |
| `luna` | `gpt-6-luna` | Focused, high-volume tasks; the cheapest | $ |

Other GPT-6 IDs Codex lists: `gpt-6.2-astra`, `gpt-6-astra`, `gpt-6.1-sol`. Availability
follows your plan or API project; `gpt-6.3-astra` may not appear for every account.

**GPT-5.x retired from Codex for ChatGPT sign-in**: `gpt-5.4` / `gpt-5.4-mini` on
2026-08-31, `gpt-5.3-codex-spark` on 2026-09-14, `gpt-5.5` on 2026-10-14, and `gpt-5.6-sol` /
`gpt-5.6-terra` left the picker on 2026-12-02. API-key sessions keep them. The old aliases stay
for existing plans:

| Alias | Full Name |
|-------|-----------|
| `5.5` | gpt-5.5 |
| `5.4` | gpt-5.4-codex *(bills as `gpt-5.4`)* |
| `5.4-mini` | gpt-5.4-mini |
| `5.3` | gpt-5.3-codex |
| `5.2` | gpt-5.2-codex |
| `5.1` | gpt-5.1-codex |
| `5` | gpt-5-codex |
| `5-mini` | gpt-5-codex-mini |

**Pricing per million tokens** (OpenAI API standard tier, Dec 2026):

| Model | Input | Cached Input | Output |
|-------|-------|--------------|--------|
| `gpt-6.3-astra` / `gpt-6.2-astra` | $8.00 | $0.40 | $40.00 |
| `gpt-6-astra` | $10.00 | $1.00 | $50.00 |
| `gpt-6.2-sol` / `gpt-6.1-sol` | $2.00 | $0.10 | $10.00 |
| `gpt-6-sol` | $2.00 | $0.20 | $10.00 |
| `gpt-6.1-terra` | $1.00 | $0.05 | $5.00 |
| `gpt-6-luna` | $0.10 | $0.01 | $0.50 |
| `gpt-5.6-sol` | $5.00 | $0.50 | $30.00 |
| `gpt-5.6-terra` | $2.00 | $0.20 | $12.00 |
| `gpt-5.6-luna` | $0.20 | $0.02 | $1.20 |
| `gpt-5.5` | $5.00 | $0.50 | $30.00 |
| `gpt-5.4` (and `gpt-5.4-codex`) | $2.50 | $0.25 | $15.00 |
| `gpt-5.4-mini` | $0.75 | $0.075 | $4.50 |
| `gpt-5.4-nano` | $0.20 | $0.02 | $1.25 |
| `gpt-5.3-codex` / `gpt-5.2` | $1.75 | $0.175 | $14.00 |
| `gpt-5.1` | $1.25 | $0.125 | $10.00 |
| `default` (fallback) | $2.00 | $0.50 | $8.00 |

> GPT-6.x, GPT-5.6, GPT-5.5 and GPT-5.4 bill "Long" rates (2× input, 1.5× output) for the
> whole request above 272K input tokens. Codex with ChatGPT sign-in is billed by plan, so
> these are API-equivalent estimates. Override via `MAESTRO_CODEX_PRICING_JSON` if your
> workloads regularly exceed the threshold or use batch / flex / priority tiers.

**Reasoning effort**: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`,
`persistent` (the values the Codex CLI knows). Each model advertises its own subset: the
GPT-6.x Astra and Sol models reject `none`, GPT-6.1 Sol also rejects `minimal`, GPT-6 Luna
goes up to `max` but not `ultra`. When effort is omitted the models default to `medium`.

Mechanism: `-c model_reasoning_effort=<level>` config flag (injected automatically by Maestro).

`maestro doctor --full` reports the installed Codex CLI version and warns below 0.159.0.

---

## Gemini

`flash`, `flash-lite` and `pro` are the Gemini CLI's own aliases. Maestro passes them to
`gemini -m` unchanged and the CLI picks the newest model your account can use, so they move
with the CLI. Pin a full `gemini-...` ID to stay on one version.

| Alias | Resolves to (Gemini CLI, Dec 2026) | Cost |
|-------|------------------------------------|------|
| `flash` | `gemini-3.8-flash` | $$ |
| `flash-lite` | `gemini-3.5-flash-lite` | $ |
| `pro` | `gemini-3.1-pro-preview` with preview access, otherwise the CLI's default Pro model | $$$ |
| `flash-3` | `gemini-3-flash-preview` *(pinned by Maestro)* | $$ |
| `pro-3` / `pro-3.1` | `gemini-3.1-pro-preview` *(pinned by Maestro)* | $$$ |
| `auto` | Maestro's model routing (see below) | varies |

Until 2.5.8 Maestro pinned `flash`, `flash-lite` and `pro` to Gemini 2.5. Google shut down
`gemini-2.5-flash` and `gemini-2.5-pro` on 2026-12-01; `gemini-3-pro-preview` shut down on
2026-03-09 and `gemini-3.1-flash-lite` shuts down on 2027-05-07.

**Pricing per million tokens** (Google AI standard tier; the CLI aliases price as the model
the CLI picks for an account with access to the newest models):

| Model | Input | Cached Input | Output |
|-------|-------|--------------|--------|
| `gemini-3.8-flash` / `gemini-3.6-flash` | $1.50 | $0.15 | $7.50 |
| `gemini-3.5-flash-lite` | $0.30 | $0.03 | $2.50 |
| `gemini-3.1-flash-lite` | $0.25 | $0.025 | $1.50 |
| `gemini-3.1-pro-preview` (prompt <= 200K tokens) | $2.00 | $0.20 | $12.00 |
| `gemini-3-flash-preview` | $0.50 | $0.05 | $3.00 |
| `gemini-2.5-flash-lite` | $0.10 | $0.01 | $0.40 |

Gemini 3.8 Flash and 3.6 Flash cost half that (0.75 / 0.075 / 3.75) until 2026-12-31; the
table lists the price from 2027-01-01. Gemini 3.1 Pro Preview bills $4 / $0.40 / $18 above
200K input tokens. The Gemini 2.5 and 3.0 rows stay in the table for older runs.

Gemini does not expose reasoning effort control. Use model selection (Pro vs Flash) instead.

Mechanism: model set via `-m <model>` flag (injected automatically by Maestro).

---

## Copilot (GitHub Copilot CLI)

Access multiple model families via a single GitHub Copilot subscription. The family aliases
point at the newest model of each family; any full Copilot model ID that starts with
`claude-`, `gpt-` or `gemini-` (for example `gpt-6-astra`, `gemini-4-hydrogen`) is accepted
without a warning.

| Alias | Copilot model ID | Plans |
|-------|------------------|-------|
| `opus` | `claude-opus-5.6` | Pro+, Max, Business, Enterprise |
| `sonnet` | `claude-sonnet-5.6` | all |
| `haiku` | `claude-haiku-5.5` | all |
| `fable` | `claude-fable-5.2` | Pro+, Max, Business, Enterprise |
| `astra` | `gpt-6.3-astra` | Pro+, Max, Business, Enterprise |
| `sol` | `gpt-6.2-sol` | Pro+, Max, Business, Enterprise |
| `terra` | `gpt-6.1-terra` | all |
| `luna` | `gpt-6-luna` | all |
| `gpt-5.3-codex` | `gpt-5.3-codex` | all |
| `gemini-flash` | `gemini-3.8-flash` | all |

Model availability follows your plan and your organization's model policy; check the
`/model` picker in the Copilot CLI. Copilot Pro has no Opus, Fable, GPT-6.2 Sol or GPT-6.3
Astra, so on that plan `model: auto` fails whenever it routes a task to the `opus` tier: pin
`sonnet` there instead.

**Retired from Copilot.** These pinned aliases stay so that existing plans still validate,
but Copilot no longer serves the models: `opus-fast` (Opus 4.6 fast, 2026-06-29), `opus-4.5`,
`sonnet-4.5`, `sonnet-4`, `gpt-5.4-codex`, `gpt-5.2-codex`, `gpt-5.1-codex`,
`gpt-5.1-codex-mini`, `gpt-5.1-codex-max`, `gpt-5.2`, `gpt-5.1`, `gpt-5-mini`, `gpt-4.1`,
`gemini-pro` (Gemini 2.5 Pro, 2026-07-31) and `gemini-3-pro` (Gemini 3 Pro, 2026-03-26).
Opus 4.6 and Sonnet 4.6, which `opus` and `sonnet` pointed at until 2.5.8, retired on
2026-09-01. (`grok`/`grok-code-fast-1` was removed earlier, on 2026-05-15.)

Copilot does not expose reasoning effort control. Use model routing for capability tiers.
Copilot bills from the subscription, not per token, so Maestro reports no `cost_usd` for
Copilot tasks.

Mechanism: `copilot --autopilot --silent --no-color --model <model> -p <prompt>`.

Environment variables: `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN` (auth), `COPILOT_MODEL` (default model).

---

## Qwen

Model IDs are Alibaba Model Studio (DashScope) IDs. Pin a full ID (`qwen3.7-max`, ...) to
stay on one version.

| Alias | Full Name | Cost |
|-------|-----------|------|
| `coder` | `qwen3.7-plus` | $$ |
| `coder-turbo` / `flash` | `qwen3.8-flash` | $ |
| `max` | `qwen4-max` | $$$ |
| `plus` | `qwen3.7-plus` | $$ |
| `qwq` | `qwen3.8-max` | $$$ |

Until 2.5.8 these aliases named `qwen-coder-plus`, `qwen-coder-turbo` and `qwq-plus`, which
Alibaba retired on 2026-10-10, and `qwen-max` / `qwen-plus`, which retire on 2027-03-01.

**Pricing per million tokens** (Model Studio, international deployment; cache hits bill at
10% of input):

| Model | Input | Cached Input | Output |
|-------|-------|--------------|--------|
| `qwen4-max` | $1.50 | $0.15 | $4.50 |
| `qwen3.8-max` | $2.00 | $0.20 | $6.00 |
| `qwen3.8-flash` | $0.15 | $0.015 | $0.47 |
| `qwen3.7-max` | $2.50 | $0.25 | $7.50 |
| `qwen3.7-plus` (prompt <= 256K tokens) | $0.40 | $0.04 | $1.60 |
| `qwen3.6-plus` (prompt <= 256K tokens) | $0.50 | $0.05 | $3.00 |
| `default` (fallback) | $2.00 | $0.50 | $8.00 |

Above 256K input tokens, `qwen3.7-plus` bills $1.20 / $4.80 and `qwen3.6-plus` $2 / $6.

Qwen does not expose reasoning effort control. Use model selection instead.

Mechanism: `qwen --model <model> --prompt "<prompt>"`. Install with
`npm install -g @qwen-code/qwen-code`; `maestro doctor` checks for `qwen` on PATH. (Before
2.5.9 Maestro called `qwen-code`, an executable the package has never installed.)

Environment variable: `DASHSCOPE_API_KEY` (auth).

---

## Ollama (local models)

| Alias | Full Name | Cost |
|-------|-----------|------|
| `llama3` | llama3 | Free |
| `llama3.1` | llama3.1 | Free |
| `llama3.2` | llama3.2 | Free |
| `codellama` | codellama | Free |
| `mistral` | mistral | Free |
| `mixtral` | mixtral | Free |
| `phi3` | phi3 | Free |
| `qwen2` | qwen2 | Free |
| `qwen2.5-coder` | qwen2.5-coder | Free |
| `deepseek-coder` | deepseek-coder | Free |
| `deepseek-coder-v2` | deepseek-coder-v2 | Free |
| `starcoder2` | starcoder2 | Free |
| `llama4` | llama4 | Free |
| `qwen3` | qwen3 | Free |
| `qwen3-coder` | qwen3-coder | Free |
| `deepseek-r1` | deepseek-r1 | Free |
| `deepseek-v3` | deepseek-v3 | Free |
| `gemma3` | gemma3 | Free |
| `phi4` | phi4 | Free |
| `gpt-oss` | gpt-oss | Free |
| `qwen4` | qwen4 | Free |
| `qwen3.8` | qwen3.8 | Free |
| `qwen3.6` | qwen3.6 | Free |
| `qwen3.5` | qwen3.5 | Free |
| `qwen3-coder-next` | qwen3-coder-next | Free |
| `gemma4` | gemma4 | Free |
| `devstral-2` | devstral-2 | Free |
| `devstral-small-2` | devstral-small-2 | Free |
| `mistral-5-nano` | mistral-5-nano | Free |
| `nemotron-3.5-lightning` | nemotron-3.5-lightning | Free |

All Ollama models run locally -- zero API cost. Unknown model names are passed through as-is (supports any model available via `ollama pull`).

Requires `ollama` CLI on PATH with models pulled. Set `OLLAMA_HOST` to override the default server address (`http://localhost:11434`).

---

## Llama (llama.cpp / llama-cli)

| Alias | Full Name | Cost |
|-------|-----------|------|
| `llama3` | llama-3-8b | Free |
| `llama3.1` | llama-3.1-8b | Free |
| `llama3.2` | llama-3.2-3b | Free |
| `codellama` | codellama-13b | Free |
| `phi3` | phi-3-mini | Free |
| `mistral` | mistral-7b | Free |
| `qwen2.5-coder` | qwen2.5-coder-7b | Free |
| `llama4-scout` | llama-4-scout-17b-16e | Free |
| `llama4-maverick` | llama-4-maverick-17b-128e | Free |

All Llama models run locally via llama.cpp -- zero API cost. Unknown model names are passed through as-is.

Llama does not expose reasoning effort control. Use model selection instead.

Requires `llama-cli` on PATH. Set `LLAMA_MODEL_DIR` to the directory containing model files; relative model names are resolved against it.

Mechanism: `llama-cli -m <model> -p "<prompt>" --no-display-prompt`.

Environment variable: `LLAMA_MODEL_DIR` (directory containing model files).

---

## Automatic Model Routing

Set `model: auto` on any engine task to let Maestro select the best model based on task complexity.

Complexity signals:
- **Tags**: `security`/`architecture`/`critical`/`audit` → high tier; `trivial`/`typo`/`config`/`docs` → low tier
- **Prompt length**: longer prompts suggest higher complexity
- **Dependencies**: more dependencies increase complexity score
- **Context mode**: `recursive`/`map_reduce` boost complexity
- **Judge presence**: tasks with judges score higher

### Routing tiers per engine

| Engine | Low | Medium | High |
|--------|-----|--------|------|
| Claude | haiku | sonnet | opus |
| Codex | luna | sol | astra *(GPT-6 family since 2026-12-27)* |
| Gemini | flash-lite | flash | pro *(Gemini CLI aliases)* |
| Copilot | haiku | sonnet | opus *(needs Copilot Pro+ or a business plan)* |
| Qwen | coder-turbo | coder | max |
| Ollama | phi3 | llama3 | mixtral |
| Llama | llama-3.2-3b | llama-3-8b | codellama-13b |

### Routing strategies

Set `routing_strategy:` at plan level to bias the routing:

| Strategy | Effect |
|----------|--------|
| `cost_optimized` | Pushes towards cheaper models |
| `quality_first` | Pushes towards more capable models |
| `balanced` | Default -- no bias |

DAG structural signals (fan-out > 3, depth > 4, upstream failure rate > 0.3) also influence routing decisions.

---

## Pricing Table Overrides

Per-engine pricing tables can be overridden via environment variables:

| Env Var | Engine |
|---------|--------|
| `MAESTRO_CODEX_PRICING_JSON` | Codex |
| `MAESTRO_CLAUDE_PRICING_JSON` | Claude |
| `MAESTRO_GEMINI_PRICING_JSON` | Gemini |
| `MAESTRO_QWEN_PRICING_JSON` | Qwen |

Override format: `'{"model":{"input_per_million":X,"cached_input_per_million":Y,"output_per_million":Z}}'`

Copilot uses subscription-based pricing (no per-token cost). Ollama is zero-cost (local).

---

## Judge Presets

### Named Presets

Available via `judge.preset`:

| Preset | Focus | Threshold | Aggregation |
|--------|-------|-----------|-------------|
| `code_quality` | Correctness, code style, error handling | 0.6 | weighted_mean |
| `security_audit` | Input validation, authentication, data protection | 0.7 | min |
| `ai_slop_detection` | Filler preamble, hedging, repetition, specificity, trailing summary | 0.6 | weighted_mean |

### CWE Security Profiles

4 judge presets mapped to CWE vulnerability categories, available via `judge.preset`:

| Preset | CWE Coverage | Criteria | Threshold | Aggregation |
|--------|-------------|----------|-----------|-------------|
| `cwe_injection` | CWE-89 (SQL), CWE-78 (Command), CWE-79 (XSS), CWE-22 (Path Traversal) | 4 rubrics | 0.8 | min |
| `cwe_auth` | CWE-287 (Auth), CWE-284 (Access Control), CWE-256 (Credentials), CWE-384 (Sessions) | 4 rubrics | 0.8 | min |
| `cwe_data_exposure` | CWE-200 (Data Exposure), CWE-327 (Crypto), CWE-209 (Error Leakage) | 3 rubrics | 0.7 | min |
| `cwe_top_25` | Injection + Access Control + Data + Resources + Config (OWASP Top 25) | 5 rubrics | 0.75 | min |

All CWE presets use `aggregation: min` -- every criterion must individually pass. Use these for targeted vulnerability scanning instead of the general `security_audit` preset.

Example:

```yaml
judge:
  preset: cwe_injection
  on_fail: retry
```
