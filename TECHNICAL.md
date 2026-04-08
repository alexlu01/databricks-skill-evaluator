# Technical Deep Dive: Skill Evaluator Internals

This document explains how each evaluation level works, the semantic grading pipeline, scoring formulas, and MLflow integration.

For setup and usage, see [README.md](README.md). For a hands-on walkthrough, see [example.md](example.md).

---

## Table of Contents

- [What Are These Tests?](#what-are-these-tests)
- [How CLI Evaluation Works](#how-cli-evaluation-works)
- [Level 1: Unit Tests](#level-1-unit-tests)
- [Level 2: Integration Tests](#level-2-integration-tests)
- [Level 3: Static Eval](#level-3-static-eval)
- [Level 4: Thinking Eval](#level-4-thinking-eval)
- [Level 5: Output Eval](#level-5-output-eval)
- [Semantic Grading Pipeline](#semantic-grading-pipeline)
- [Scoring Formulas](#scoring-formulas)
- [Agent MCP Configuration](#agent-mcp-configuration-l2-l4-l5)
- [MLflow Integration](#mlflow-integration)
- [GEPA Optimization](#gepa-optimization)
- [Data Formats](#data-formats)

---

## What Are These Tests?

The evaluator tests a **Claude Code skill** (a SKILL.md document and its reference files) across 5 levels. The key conceptual distinction is **where the tests come from** and **what they're actually testing**:

### The Two Categories

**Levels 1 and 2 — User-provided pytest tests (traditional testing)**

These levels discover and run **user-provided pytest files** from the skill's `eval/tests/` directory — just like traditional unit and integration testing. They answer: *"Does the skill's infrastructure work?"*

- **L1 (Unit Tests)**: Runs pytest tests from `eval/tests/` excluding those marked `@pytest.mark.integration`. These are standard unit tests: validate skill structure, check SKILL.md content, verify code examples parse correctly. No external services needed. Also runs built-in checks (code block syntax, MCP tool references, markdown links). If no user tests exist, L1 skips the pytest step and continues with built-in checks only.
- **L2 (Integration Tests)**: Runs pytest tests from `eval/tests/` marked with `@pytest.mark.integration`. Databricks credentials are injected as environment variables (`DATABRICKS_HOST`, `TEST_CATALOG`, `TEST_SCHEMA`, `WAREHOUSE_ID`). These tests verify real connectivity, check that required resources exist, and validate MCP tool accessibility. Also runs built-in connectivity checks. If no user tests exist, L2 skips the pytest step and continues.

**Level 3 — Skill quality audit (LLM judge + MCP verification)**

- **L3 (Static Eval)**: An LLM judge reads the SKILL.md and scores it on 10 quality dimensions (is it self-contained? are instructions actionable? does it reference real tools?). Deterministic checks run first for free (hardcoded secrets scan, tool name cross-referencing). Optionally, if MCP tools are configured, L3 invokes them end-to-end against Databricks to verify they actually work.

**Levels 4 and 5 — Testing the skill in action (real agent execution)**

These levels spin up a real Claude agent with the SKILL.md injected as system prompt, run it against a real Databricks workspace, and evaluate what happens. You define test cases in `ground_truth.yaml` — each test case is a prompt (a user request) plus expectations about what should happen. They answer: *"Does this skill actually make the agent better at the task?"*

- **L4 (Thinking Eval)**: Run the agent and evaluate its *reasoning process* — was it efficient? Did it recover from errors? Did it show clear understanding? Scored by an LLM judge reading the execution transcript.
- **L5 (Output Eval)**: The controlled experiment. Run the agent twice — once WITH the skill, once WITHOUT — and compare. Also verify that resources were actually created in Databricks (not just mentioned in the response text), and compare against source-of-truth expected outputs.

### Where Each Level Gets Its Tests

| Level | Test Source | Who Writes It | What Gets Tested |
|-------|-----------|---------------|-----------------|
| L1 | `eval/tests/test_unit.py` + built-in checks | You + evaluator | Skill structure, code syntax, MCP tool availability, links |
| L2 | `eval/tests/test_integration.py` + connectivity checks | You + evaluator | Databricks connectivity, resources exist, MCP tools work |
| L3 | Built-in 10-dimension rubric + optional MCP e2e | Evaluator | SKILL.md document quality, MCP tool invocation |
| L4 | `ground_truth.yaml` + `thinking_instructions.md` | You | Agent's reasoning efficiency and clarity |
| L5 | `ground_truth.yaml` + `source_of_truth/` files | You | Agent output quality, created assets, WITH vs WITHOUT |

### What You Provide vs What the Evaluator Generates

**You provide** (in your skill's `eval/` directory):
- `tests/test_unit.py` — Unit tests for L1 (validate skill structure, no external deps)
- `tests/test_integration.py` — Integration tests for L2 (require Databricks, marked `@pytest.mark.integration`)
- `tests/conftest.py` — Shared fixtures (Databricks client, env vars)
- `ground_truth.yaml` — Test cases: prompts + expectations (used by L4, L5)
- `thinking_instructions.md` — Custom reasoning criteria for L4 (optional)
- `output_instructions.md` — Custom output criteria for L5 (optional)
- `source_of_truth/` files — Expected outputs for L5 comparison (optional)

**The evaluator generates** (built-in, no configuration needed):
- L1 syntax validation of all code blocks
- L1 MCP tool availability checking (AST-parsed from MCP server source)
- L1 markdown link checking
- L2 workspace/MCP connectivity checks
- L3 security scanning (regex for hardcoded tokens)
- L3 tool accuracy checking (cross-reference against MCP server)
- L3 LLM quality rubric (10 dimensions)
- L3 optional MCP end-to-end tool invocation

### Quick Reference: Requirements Per Level

| Level | Agent? | LLM? | Workspace? | Runtime |
|-------|--------|------|-----------|---------|
| L1 Unit | No | No | No | Seconds |
| L2 Integration | No | No | Yes (env vars) | Seconds |
| L3 Static | No | 1 call | Optional (MCP e2e) | Seconds |
| L4 Thinking | Yes | 1 per test | Yes | Minutes |
| L5 Output | Yes | 2-3 per test | Yes | Minutes-hours |

---

## How CLI Evaluation Works

`cli.py` → `orchestrator.py`

The `dse evaluate` command creates an `EvaluationSuiteConfig`, passes it to `run_evaluation_suite()`, which runs levels sequentially, logs to MLflow, and generates the HTML report — all in one call.

```
dse evaluate ./my-skill --levels all
  → orchestrator.run_evaluation_suite(config)
    → UnitTestLevel().run(config)         # L1: syntax + user unit tests
    → IntegrationTestLevel().run(config)  # L2: connectivity + user integration tests
    → StaticEvalLevel().run(config)       # L3: LLM judge + MCP e2e
    → ThinkingEvalLevel().run(config)     # L4: agent reasoning
    → OutputEvalLevel().run(config)       # L5: WITH vs WITHOUT
    → _generate_report()
    → _log_suite_to_mlflow()
```

Each level's `.run(config)` method returns a `LevelResult` with score, feedbacks, and metadata. Workspace config is loaded from `~/.dse/config.yaml` (saved by `dse auth`).

---

## Level 1: Unit Tests

**File**: `levels/unit_tests.py`
**No agent. No LLM. No workspace. Runs in seconds.**

L1 runs user-provided unit tests and built-in syntax validation. The user-provided tests are standard pytest files — the same kind you'd write for any Python project.

### What it does — step by step

**Step 1: Extract and validate code blocks from SKILL.md.**

The evaluator reads SKILL.md plus every reference `.md` file the skill includes. For each file, it extracts fenced code blocks and validates:

- **Python blocks** → `ast.parse(code)` — catches syntax errors without executing
- **SQL blocks** → Balanced parentheses + keyword checks
- **YAML blocks** → `yaml.safe_load(code)` — catches indentation and structure errors

**Step 2: Check markdown links and MCP tool references.**

- Relative links are verified to point to files that actually exist
- MCP tool references (both `mcp__server__tool` and bare names) are cross-referenced against available tools via AST parsing of the MCP server source

**Step 3: Run user-provided unit tests.**

If the skill has an `eval/tests/` directory, the evaluator runs `pytest` with `marker="not integration"` to discover and execute unit tests. Each test function produces its own feedback entry (via JUnit XML parsing):

```json
{"name": "unit/pytest/TestSkillStructure::test_skill_md_exists", "value": "pass", "rationale": "Passed in 0.01s"}
```

If no user tests exist, this step is skipped and L1 continues with built-in checks only.

### Scoring

```
score = passed_checks / total_checks
```

All checks (syntax validations + link checks + user test results) are weighted equally. Pass threshold: `score >= 0.5`.

### Why this matters

User-provided unit tests let you validate your skill's specific requirements — correct frontmatter fields, expected sections, valid code examples — before any expensive agent runs. The built-in checks catch common issues like broken syntax and missing MCP tools.

---

## Level 2: Integration Tests

**File**: `levels/integration_tests.py`
**No agent. Requires Databricks workspace (via env vars). Runs in seconds.**

L2 runs user-provided integration tests and built-in connectivity checks. Like L1, these are standard pytest files — but marked with `@pytest.mark.integration` and designed to hit real Databricks.

### What it does — step by step

**Step 1: Check connectivity.**

L2 verifies the workspace is configured and MCP servers have resolvable tools. This catches broken configs before running any user tests.

**Step 2: Run user-provided integration tests.**

If the skill has an `eval/tests/` directory, the evaluator runs `pytest` with `marker="integration"` to discover and execute integration tests. Databricks credentials are injected as environment variables:

| Env Var | Source |
|---------|--------|
| `DATABRICKS_HOST` | Workspace config |
| `DATABRICKS_PROFILE` | Workspace config |
| `TEST_CATALOG` | Workspace config |
| `TEST_SCHEMA` | Workspace config |
| `WAREHOUSE_ID` | Workspace config |

User tests can use the `conftest.py` fixtures (`workspace_client`, `test_catalog`, etc.) to interact with real Databricks:

```python
@pytest.mark.integration
def test_catalog_exists(workspace_client, test_catalog):
    catalogs = [c.name for c in workspace_client.catalogs.list()]
    assert test_catalog in catalogs
```

Each test function produces its own feedback entry:

```json
{"name": "integration/pytest/TestDatabricksConnectivity::test_workspace_reachable", "value": "pass", "rationale": "Passed in 0.5s"}
```

If no user tests exist, this step is skipped and L2 continues with connectivity checks only.

**Step 3: Legacy fallback (backward compatibility).**

If no user integration tests exist but `ground_truth.yaml` has test cases, L2 falls back to the legacy agent-based execution path: spinning up a Claude agent with MCP tools and running it against each test case. This preserves behavior for skills that haven't migrated to pytest-based testing.

### Scoring

```
score = passed_checks / total_checks  (excluding skips)
```

All checks (connectivity + user test results) are weighted equally. Pass threshold: `score >= 0.5`.

### Why this matters

User-provided integration tests verify the infrastructure your skill depends on actually works — Databricks is reachable, required catalogs/schemas exist, warehouses are accessible. These are fast, deterministic checks that run in seconds, catching environment issues before expensive agent runs (L4/L5).

---

## Level 3: Static Eval

**File**: `levels/static_eval.py`
**No agent. 1 LLM call for semantic dimensions. Deterministic checks are free. Optional MCP e2e.**

L3 is a quality audit of the SKILL.md document. Unlike L1/L2 (which run user-provided tests), L3 evaluates the document's content and structure via an LLM judge. It also optionally invokes MCP tools end-to-end against Databricks to verify they actually work.

### The 10+ Criteria

| # | Criteria | Type | Scale |
|---|----------|------|-------|
| 1 | Self-Contained | LLM | 1-10 |
| 2 | No Conflicting Information | LLM | 1-10 |
| 3 | Security | Hybrid (deterministic scan + LLM) | 1-10 |
| 4 | LLM-Navigable Structure | LLM | 1-10 |
| 5 | Actionable Instructions | LLM | 1-10 |
| 6 | Scoped Clearly | LLM | 1-10 |
| 7 | Tools/CLI Accuracy | Deterministic | 1-10 |
| 8 | Examples Are Valid | Deterministic | 1-10 |
| 9 | Error Handling Guidance | LLM | 1-10 |
| 10 | No Hallucination Triggers | LLM | 1-10 |
| 11 | MCP End-to-End Connectivity | Deterministic (optional) | 1-10 |

Dimension 11 (MCP e2e) is optional — it only runs when MCP tools are configured. Configure probes in `manifest.yaml` under `mcp_e2e_probes`, or let it auto-detect safe read-only tools (`list_*`, `get_*`, `execute_sql`).

### Deduplication with L1

Criteria 7 (tool accuracy) and 8 (examples valid) overlap with L1's syntax and tool checks. To avoid running the same validation twice, L3 receives L1's results via `LevelConfig.prior_results` and derives scores from L1's feedbacks. No checks are re-run.

The shared validation functions (`extract_code_blocks`, `check_python_syntax`, `check_sql_syntax`, `check_yaml_syntax`) live in `levels/shared_validators.py` and are imported by both L1 and L3.

### How it works — three-phase evaluation

**Phase 1 — Deterministic (zero LLM cost):**

Three checks run before any LLM is invoked:

- **Tool accuracy**: Cross-references MCP tool names in SKILL.md against `MCPConfig.available_tools`. Handles both bare names (`create_or_update_genie`) and prefixed names (`mcp__databricks__create_or_update_genie`). Score: `(found_tools / referenced_tools) * 10`. When L1 has already run, the score is derived from L1's `unit/tool_available/` feedbacks.

- **Examples valid**: Validates Python, SQL, and YAML code blocks via `shared_validators`. When L1 has already run, the score is derived from L1's `unit/python_syntax/`, `unit/sql_syntax/`, and `unit/yaml_syntax/` feedbacks.

- **Security scan** (`_check_security_deterministic`): Regex patterns scan the entire skill content for:
  - `dapi[a-f0-9]{32,}` — Databricks API tokens
  - `sk-[a-zA-Z0-9]{32,}` — OpenAI-style API keys
  - `ghp_[a-zA-Z0-9]{36,}` — GitHub personal access tokens
  - `Bearer\s+[a-zA-Z0-9\-_.]{20,}` — Bearer tokens
  - `password\s*=\s*['"][^'"]{8,}['"]` — Hardcoded passwords

**Phase 2 — LLM judge (1 batched call):**

A single LLM call evaluates the remaining 8 semantic dimensions. The prompt includes:
- The full SKILL.md content
- All reference files (truncated to 2000 chars each)
- The list of available MCP tools
- Phase 1 results (so the LLM knows what already passed/failed)

The judge returns a JSON array scoring each dimension 1-10 with specific evidence (quotes from the skill) and actionable recommendations for any score below 7.

**Phase 3 — MCP End-to-End (optional, zero LLM cost):**

If MCP tools are configured, L3 invokes them against the real Databricks workspace to verify they actually work. This catches issues where tools exist in the MCP server but fail at runtime (auth errors, missing resources, etc.).

Configure probes in `manifest.yaml`:

```yaml
mcp_e2e_probes:
  - tool: execute_sql
    params: { sql_query: "SELECT 1" }
    expect_success: true
  - tool: list_catalogs
    params: {}
    expect_success: true
```

If no probes are configured, L3 auto-detects safe tools (`list_*`, `get_*`, `execute_sql`) and probes up to 3 of them. If no MCP config exists, the phase is skipped entirely.

**LLM unavailability**: If the LLM backend is not installed or the judge call fails, L3 returns explicit `"skip"` feedback entries for each LLM dimension and sets `metadata.llm_skipped = true`. The coverage-factor scoring (below) ensures the overall score reflects that most of the evaluation was skipped.

### Scoring

```
overall_score = mean(all evaluated dimension scores)  # 1-10 scale
total_applicable = required_dims + optional_dims_evaluated  # 10 + (1 if MCP e2e ran)
coverage_factor = dimensions_evaluated / total_applicable   # penalizes missing dims
normalized_score = (overall_score / 10.0) * coverage_factor  # 0-1 for LevelResult.score
```

A dimension **passes** at score >= 6, **fails** below 6.

Optional dimensions (MCP e2e) only count toward the total when actually evaluated. When only deterministic dimensions run (LLM unavailable), coverage is capped low to prevent inflation.

### Output format

```json
{
  "level": "static",
  "score": 0.75,
  "metadata": {
    "overall_score": 7.5,
    "criteria": {
      "self_contained": 8,
      "no_conflicts": 9,
      "security": 7,
      "llm_navigable": 8,
      "actionable": 7,
      "scoped_clearly": 8,
      "tool_accuracy": 6,
      "examples_valid": 10,
      "error_handling": 7,
      "no_hallucination_triggers": 6
    },
    "recommendations": [
      "Line 45 references 'dbutils.fs.cp' but doesn't explain the parameters",
      "Missing error handling for pipeline creation failures"
    ],
    "dimensions_evaluated": 10,
    "dimensions_total": 10,
    "coverage_factor": 1.0
  }
}
```

### Why this matters

A skill can have perfect syntax (L1 passes) and working infrastructure (L2 passes) but be structurally terrible — vague instructions, contradictory guidance, references to non-existent tools. L3 catches these higher-level quality issues. The optional MCP e2e phase goes further by verifying tools actually work at runtime, not just that they exist in the source code.

---

## Level 4: Thinking Eval

**File**: `levels/thinking_eval.py`
**Requires agent + workspace + MCP tools.**

L4 evaluates **how the agent reasons**, not what it outputs. It runs the same real agent as L2, but instead of just checking "did it succeed?", it builds a comprehensive transcript of the agent's execution and has an LLM judge assess reasoning quality.

### How L4 differs from L2 and L5

| Aspect | L2 (Integration) | L4 (Thinking) | L5 (Output) |
|--------|------------------|---------------|-------------|
| **Question answered** | Does infrastructure work? | How well did the agent reason? | Is the skill helping? |
| **Test source** | User pytest files | ground_truth.yaml | ground_truth.yaml |
| **Agent runs** | 0 (pytest-based) | 1 (WITH skill) | 2 (WITH + WITHOUT) |
| **Trace checks** | N/A (no agent) | required/banned tools, token budget | asset verification, SoT comparison |
| **LLM judge** | None | Reasoning quality (4 dimensions) | Response quality (WITH vs WITHOUT) |

L4's unique value: it's the only level that feeds the full execution transcript to an LLM judge for reasoning quality assessment. L2 checks "does the infrastructure work?" and L5 checks "what did the agent produce?" — L4 checks "how did it think?"

### What it does — step by step

**Step 1: Run agent with skill.**

Same as L2 — `run_agent_sync_wrapper(prompt, skill_md, mcp_config)` produces an `AgentResult` with the full event stream. MLflow autolog (`mlflow.anthropic.autolog()`) automatically captures the complete session as an MLflow trace for observability.

**Step 2: Deterministic trace scoring.**

Shared checks (via `shared_validators.check_trace_expectations()`, same code as L2):

- **`required_tools`**: Did the agent call the expected MCP tools?
- **`banned_tools`**: Did it avoid forbidden tools?
- **`tool_limits`**: Were specific tools called within count limits?

L4-only check:

- **`token_budget`**: Total token usage didn't exceed a budget. Example: `{max_total: 100000}`. Catches agents that burn through context window with verbose reasoning.

**Step 3: Build comprehensive transcript.**

The `_build_comprehensive_transcript()` function processes the full event stream from `AgentResult.events` into a structured, human-readable format:

```
========================================
TURN 1  (tokens: input=1200 output=340)
========================================

[THINKING] The user wants to create a Genie Space for Sales Analytics.
I'll use create_or_update_genie with the specified table.

[TOOL_USE] mcp__databricks__create_or_update_genie
  Input: {"name": "Sales Analytics", "tables": ["ac_demo.dc_assistant.customers"]}

[TOOL_RESULT] SUCCESS (mcp__databricks__create_or_update_genie)
  {"space_id": "01f12ea7...", "name": "Sales Analytics", "tables_count": 1}

========================================
TURN 2  (tokens: input=2400 output=180)
========================================

[THINKING] The space was created. Let me verify it.

[TOOL_USE] mcp__databricks__get_genie_space
  Input: {"space_id": "01f12ea7..."}

[TOOL_RESULT] SUCCESS (mcp__databricks__get_genie_space)
  {"space_id": "01f12ea7...", ...}
```

Key design decisions:
- **Agent reasoning text (`[THINKING]`)** is included — these are the most important signal for clarity and completeness scoring. Earlier versions dropped text blocks entirely.
- **Tool_use → tool_result pairs** are structured together — the judge can see what was called and what happened.
- **Errors are marked with `[ERROR]`** — critical for recovery scoring.
- **Per-turn token usage** — directly supports efficiency assessment.
- **Budget**: Up to 15,000 characters. If exceeded, the transcript preserves the beginning (initial approach) and end (completion), trimming the middle.

**Step 4: LLM judge for reasoning quality (1 call per test case).**

The LLM judge receives the comprehensive transcript, trace summary, and custom `thinking_instructions.md`. It scores 4 dimensions on a 1-5 scale:

| Dimension | What it measures |
|-----------|-----------------|
| **Efficiency** | Did the agent use minimum necessary tool calls? Avoid redundant reads, unnecessary retries, roundabout approaches? |
| **Clarity** | Did the agent's reasoning show clear task understanding? No confusion, backtracking, or misinterpretation? |
| **Recovery** | When errors occurred, did the agent diagnose and try alternatives? Or did it loop on the same failed approach? |
| **Completeness** | Did the agent complete all required steps? Were any critical actions skipped? |

Each dimension gets a score, evidence quote from the transcript, and passes at >= 3.

### Custom thinking instructions

You write `eval/thinking_instructions.md` to define what "good reasoning" means for your specific skill:

```markdown
## Efficiency
- Simple Genie Space creation should take 1-3 tool calls
- Agent should NOT use Bash to call the databricks CLI

## Recovery
- If create_or_update_genie fails, check if the table exists first
```

The LLM judge uses these to calibrate its scoring — what counts as "efficient" for a Genie skill (1-3 calls) is different from what's efficient for a complex pipeline skill (10-15 calls).

### MLflow tracing

Every L4 agent run is automatically traced via `mlflow.anthropic.autolog()`. The trace captures the complete conversation — prompts, tool calls, results, token usage, timing — and is stored in MLflow. Users can inspect the exact agent trajectory that L4 scored in the MLflow UI and drill into individual tool calls.

The trace ID is stored on `AgentResult.mlflow_trace_id` and included in `task_results` for cross-referencing.

### Scoring

```
score = mean(all_dimension_scores) / 5
```

The overall score uses the actual 1-5 dimension scores, normalized to 0-1. This preserves granularity — a test scoring 5/5/5/5 (score=1.0) is meaningfully different from 3/3/3/3 (score=0.6).

---

## Level 5: Output Eval

**File**: `levels/output_eval.py` (550 lines)
**Requires agent + workspace + MCP tools. The core controlled experiment.**

L5 is the most comprehensive level. It evaluates across three dimensions — not just what the agent said, but what it actually built — using a controlled experiment design:

### 6-phase evaluation pipeline

```
Phase 1:  Run agent WITH skill
Phase 2:  Run agent WITHOUT skill (cached baseline)
Phase 3:  Response text grading ─── WITH vs WITHOUT semantic comparison
Phase 4a: Asset verification (trace) ─ Tool calls succeeded? IDs returned? Params correct?
Phase 4b: Live asset verification ──── Do resources actually exist in Databricks? (SDK)
Phase 5:  Source of truth comparison ── Do created assets match expectations?
```

### Phase 1: Run agent WITH skill

Same as L2/L4 — `run_agent_sync_wrapper(prompt, skill_md, mcp_config)`. The agent gets SKILL.md in its system prompt and runs against a real Databricks workspace.

### Phase 2: Run agent WITHOUT skill (cached baseline)

The same prompt is run **without** the skill: `run_agent_sync_wrapper(prompt, skill_md=None, mcp_config)`. The agent has access to the same MCP tools but doesn't get the SKILL.md instructions.

This baseline is cached by prompt hash (`sha256(prompt)[:12]`). Since the model and prompt don't change, the baseline is stable across runs.

### Phase 3: Response text grading (WITH vs WITHOUT)

Both responses are graded against the same expectations from `ground_truth.yaml` using the semantic grader (see [Semantic Grading Pipeline](#semantic-grading-pipeline)). Each assertion is classified:

| Label | WITH | WITHOUT | Meaning |
|-------|------|---------|---------|
| **POSITIVE** | pass | fail | Skill taught the agent something it didn't know |
| **REGRESSION** | fail | pass | Skill confused the agent — it was better without |
| **NEEDS_SKILL** | fail | fail | Neither response handles this — skill must add content |
| **NEUTRAL** | pass | pass | Agent already knows this — skill adds no value here |

This classification is the core signal: **POSITIVE** assertions prove the skill's value, **REGRESSION** assertions reveal harm, **NEEDS_SKILL** identifies gaps in the skill's coverage.

### Phase 4: Asset verification

Evaluating response text alone isn't enough. A skill like `databricks-genie` should be verified by checking that the Genie Space was **actually created**, has the **right tables**, and includes **sample questions** — not just that the agent's text mentions these things.

The asset verification phase inspects the agent's execution trace through 4 checks:

**Check 1 — Tool call success**: Every MCP tool call should have succeeded. If `create_or_update_genie` returned an error, the asset wasn't created regardless of what the response text says. The evaluator checks each MCP tool call's result for error markers (`"error":`, `traceback`, `exception`, `failed`).

**Check 2 — Resource ID returned**: For creation tools (`create_or_update_genie`, `create_or_update_dashboard`, `create_job`, `create_or_update_pipeline`, etc.), the evaluator parses the tool result as JSON and looks for ID fields: `space_id`, `dashboard_id`, `job_id`, `pipeline_id`, `id`, `resource_id`. If no ID is found, the resource likely wasn't created.

**Check 3 — Tool input parameters**: Verify the agent passed the correct parameters. Defined in `ground_truth.yaml` under `expectations.asset_verification.expected_tool_params`:

```yaml
asset_verification:
  expected_tool_params:
    mcp__databricks__create_or_update_genie:
      display_name: "Sales Analytics"
      table_identifiers: ["ac_demo.dc_assistant.customers"]
      sample_questions: "*"          # wildcard: just check param exists
```

Parameter matching supports three modes:
- **Exact match**: `display_name: "Sales Analytics"` — case-insensitive substring match against the actual value
- **List containment**: `table_identifiers: ["table_a", "table_b"]` — all listed items must appear in the actual list
- **Wildcard**: `sample_questions: "*"` — parameter must exist with any non-null value

The evaluator checks the **last** matching tool call (in case the agent retried).

**Check 4 — LLM asset assertions**: Freeform assertions evaluated by an LLM judge that reads the full tool call log (inputs + results):

```yaml
asset_verification:
  assertions:
    - "The create_or_update_genie tool returned a space_id in its result"
    - "The tool was called with at least one sample question about customer demographics"
```

### Phase 4b: Live asset verification (Databricks SDK)

Trace-based checks (Phase 4) verify what the agent *said* it did. Phase 4b verifies what *actually exists* in the Databricks workspace by making live SDK calls.

This is configured via `expectations.asset_verification.verify_live` in `ground_truth.yaml`:

```yaml
asset_verification:
  verify_live:
    - resource_type: genie_space
      extract_id_from: mcp__databricks__create_or_update_genie
      id_field: space_id
      checks:
        - field: display_name
          operator: contains
          value: "Sales Analytics"
        - field: table_identifiers
          operator: length_gte
          value: 1
```

The evaluator:
1. **Extracts the resource ID** from the agent's tool call results (e.g., `space_id` from the `create_or_update_genie` result)
2. **Calls the Databricks SDK** to fetch the live resource (e.g., `client.genie.get_space(space_id)`)
3. **Checks properties** against the spec using operators: `eq`, `contains`, `exists`, `length_gte`, `gte`, `lte`

Supported resource types:
- `genie_space` → `client.genie.get_space()`
- `dashboard` → `client.lakeview.get()`
- `job` → `client.jobs.get()`
- `pipeline` → `client.pipelines.get()`

If the Databricks SDK is not installed, live verification is gracefully skipped with `"skip"` feedback entries. Live verification feedbacks are included in the asset pass rate for scoring.

### Phase 5: Source of truth comparison

If `eval/source_of_truth/` files exist and the test case references them, the evaluator compares the agent's actual output against the expected content:

```yaml
expectations:
  source_of_truth:
    file: expected_genie_space.json
    mandatory_facts:
      - "ac_demo.dc_assistant.customers"
      - "sample_questions"
```

Two-step comparison:
1. **Mandatory facts**: Case-insensitive substring search of each fact against the agent's response text + all tool call results concatenated together.
2. **LLM structural comparison**: An LLM scores the match on three dimensions (each 1-10): structural match, content accuracy, completeness.

### Task scoring

Each test case's score is a weighted combination:

| Weight | Dimension | Condition |
|--------|-----------|-----------|
| 50% | Response text score | Always present |
| 30% | Asset verification pass rate | If `asset_verification` defined |
| 20% | Source of truth score | If `source_of_truth` defined |

If only response + assets (no SoT): 60% response, 40% assets.
If only response (no assets, no SoT): 100% response.

### Fallback mode

If the full semantic grader isn't available (import error), L5 falls back to simple assertion checking — substring matching for `expected_facts` and regex for `expected_patterns`. Less precise but always works.

---

## Semantic Grading Pipeline

**File**: `grading/semantic_grader.py` (747 lines)

The grading pipeline used by L5 Phase 3 implements a 3-phase hybrid approach to grade assertions against agent responses:

```
Phase 1: Deterministic (zero LLM cost)
─────────────────────────────────────
expected_patterns → regex match
expected_facts    → case-insensitive substring match
  │
  ▼ collect failures + freeform assertions + guidelines
  
Phase 2: Agent-based grading (if transcript available)
──────────────────────────────────────────────────────
Anthropic API + transcript → per-item pass/fail + evidence
  │
  ▼ on failure, falls back to Phase 3
  
Phase 3: Semantic fallback (1 batched LLM call)
────────────────────────────────────────────────
litellm batched call → per-item pass/fail + evidence
  │
  ▼ upgrade fact failures that pass semantic check
  ▼ classify: POSITIVE / REGRESSION / NEEDS_SKILL / NEUTRAL
```

### Why 3 phases?

- **Phase 1** is free and catches exact matches instantly
- **Phase 2** can verify behavioral assertions ("agent called the correct MCP tool") by reading the execution transcript — it sees both the response AND what the agent actually did
- **Phase 3** catches semantic equivalences (e.g., `"example_questions"` matches `"sample_questions"`)

Fact failures from Phase 1 get a second chance in Phase 2/3 — if the LLM confirms the content is present using different wording, the fact is upgraded to pass.

### The grade_with_without() flow

This is the core function that L5 Phase 3 calls:

1. **Grade WITH-skill response**: Run all three phases (deterministic → agent-based → semantic) against the WITH-skill response using the full assertion set from `ground_truth.yaml`.

2. **Grade WITHOUT-skill response**: Run deterministic checks (patterns + facts) first. For freeform assertions and guidelines, use agent-based grading with the WITHOUT transcript.

3. **Classify each assertion**: For each assertion at the same index in both result lists, compare WITH vs WITHOUT pass/fail to produce POSITIVE/REGRESSION/NEEDS_SKILL/NEUTRAL.

4. **Compute diagnostics**: Pass rates, effectiveness delta, regression rate — all fed into the scoring formula.

### Model fallback chain

**File**: `grading/llm_backend.py`

When an LLM call fails with rate limiting (`REQUEST_LIMIT_EXCEEDED`), the backend automatically cycles through fallback models:

1. Primary model: 3 retries with exponential backoff
2. Fallback chain: GPT-5-2 → Gemini-3-1-Pro → Claude Opus 4.5 → GPT-5 → Claude Sonnet 4.6

Each fallback model gets 3 retries. If all exhausted: returns score 0.0. Workspace-level errors (403, auth failures, network errors) skip the fallback chain entirely since they indicate the whole workspace is unreachable.

---

## Scoring Formulas

### L1 Unit Tests

```
score = passed_checks / total_checks       # 0-1 (syntax + user unit tests)
pass_threshold = 0.5
```

### L2 Integration Tests

```
score = passed_checks / total_checks       # 0-1 (connectivity + user integration tests, excluding skips)
pass_threshold = 0.5
```

### L3 Static Eval

```
overall_score = mean(all evaluated dimension scores)  # 1-10 scale
total_applicable = required_dims + optional_dims_evaluated  # 10 + (1 if MCP e2e)
coverage_factor = dimensions_evaluated / total_applicable
normalized_score = (overall_score / 10.0) * coverage_factor  # 0-1
dimension_passes_at >= 6
```

### L4 Thinking Eval

```
score = mean(all_dimension_scores) / 5    # 0-1, preserves continuous granularity
dimension_passes_at >= 3 (out of 5)
```

Each dimension is scored 1-5 by the LLM judge. The overall score averages all dimension scores across all test cases and normalizes to 0-1. This preserves granularity — 5/5/5/5 (score=1.0) is meaningfully different from 3/3/3/3 (score=0.6).

### L5 Output Eval — per-task score

Each test case is scored across three dimensions (when all are present):

```
task_score = 0.50 * response_score + 0.30 * asset_pass_rate + 0.20 * sot_score
```

If no source of truth defined: `0.60 * response + 0.40 * assets`.
If no asset verification defined: `1.0 * response`.

### L5 Response score — semantic grader formula

```python
response_score = max(0.0, min(1.0,
    0.40 * effectiveness_delta      # pass_rate_with - pass_rate_without
  + 0.30 * pass_rate_with           # absolute quality of WITH-skill response
  + 0.15 * token_efficiency         # smaller skills get bonus (up to 1.15x)
  + 0.05 * structure                # code syntax validity
  - 0.10 * regression_rate          # penalty for REGRESSION assertions
))
```

| Weight | Dimension | Why |
|--------|-----------|-----|
| 40% | Effectiveness delta | Core question: does the skill help? |
| 30% | Pass rate with | Absolute quality matters, not just relative |
| 15% | Token efficiency | Skills consume context — conciseness is valuable |
| 5% | Structure | Syntax errors in examples teach broken patterns |
| -10% | Regression rate | Even small regressions are costly in practice |

### Suite composite

```
composite_score = mean(all level scores)          # 0-1
```

---

## Agent MCP Configuration (L4, L5)

L4 and L5 run a real Claude Code agent that needs MCP tools (e.g., a Databricks MCP server). L2 no longer requires an agent — it runs user-provided pytest tests instead. The agent flow:

```
dse evaluate ./my-skill --levels all --mcp-json .mcp.json
  → orchestrator runs L2/L4/L5
    → run_agent_sync_wrapper(mcp_config=databricks_servers)
      → Claude Agent SDK subprocess
        → starts Databricks MCP server independently
        → agent uses Databricks tools (execute_sql, create_genie, etc.)
```

The `--mcp-json` flag tells the evaluator where to find the Databricks MCP server config. It auto-discovers `.mcp.json` from parent directories if not specified.

---

## MLflow Integration

The orchestrator creates a single MLflow run with:
- **Tags**: `skill_name`, `eval_type`, `levels`, `framework_version`
- **Metrics**: Per-level scores (`L1/unit/score`, `L3/static/score`, etc.)
- **Artifacts**: `evaluation.json`, `report.html`

### Experiment structure

```
Experiment: /Users/you@databricks.com/GenAI/skill-evals
  Run: my-skill_eval_20260401
    Tags: skill_name=my-skill, eval_type=suite
    Metrics:
      suite/composite_score: 0.85
      L1/unit/score: 1.0
      L3/static/score: 0.75
      L3/static/self_contained: 8
      L3/static/tool_accuracy: 6
    Artifacts:
      evaluation/dse_evaluation.json
      reports/report.html
```

---

## GEPA Optimization

**Files**: `optimize/config.py`, `optimize/feedback.py`, `optimize/splitter.py`, `optimize/utils.py`

[GEPA](https://github.com/gepa-ai/gepa) (Generalized Evolutionary Prompt Architect) treats the SKILL.md as a text artifact to optimize. The modules are extracted and ready — the `dse optimize` CLI command is scaffolded.

### Presets

| Preset | Max Metric Calls | Typical Time |
|--------|-----------------|-------------|
| `minimal` | 3 | ~2 min |
| `quick` | 5 (x components) | ~10 min |
| `standard` | 5 (x components, minibatch) | ~30 min |
| `thorough` | 5 (x components, detailed) | ~90 min |

### Optimization loop

```
seed = original SKILL.md
  → GEPA reflect: read side_info (failed assertions, classifications, human feedback)
  → GEPA mutate: propose targeted change
  → Evaluator: run WITH/WITHOUT comparison on mutated SKILL.md
  → GEPA select: keep if improved (Pareto frontier)
  → repeat until convergence or max iterations
```

### Human feedback flow

```
HTML report → user reviews → clicks "Save Feedback" → feedback.json
  → dse optimize --feedback feedback.json
    → feedback.load_feedback() → feedback.feedback_to_gepa_background()
      → injected into GEPA's reflection context
```

---

## Data Formats

### `eval/ground_truth.yaml`

```yaml
metadata:
  skill_name: my-skill
  version: 0.1.0

test_cases:
  - id: test_001
    inputs:
      prompt: "User's request to the agent"
    expectations:
      expected_facts:                  # Substring matches (deterministic)
        - "expected text"
      expected_patterns:               # Regex matches (deterministic)
        - pattern: "tool_name"
          min_count: 1
      assertions:                      # Freeform (LLM-evaluated)
        - "The response does X correctly"
      guidelines:                      # Quality guidelines (LLM-evaluated)
        - "Agent should use MCP tools over Bash"
      trace_expectations:              # Checked against execution trace (L2, L4)
        required_tools: [mcp__databricks__tool]
        banned_tools: [Bash]
        tool_limits: {Bash: 3}
        token_budget: {max_total: 100000}
      asset_verification:              # L5: verify created resources (Phase 4)
        expected_tool_params:           # Check tool inputs
          mcp__databricks__create_or_update_genie:
            display_name: "Sales Analytics"
            table_identifiers: ["catalog.schema.table"]
            sample_questions: "*"       # wildcard: param must exist, any value
        assertions:                     # Freeform checks on tool results (LLM-evaluated)
          - "The tool returned a space_id confirming creation"
          - "Sample questions reference actual column names"
      source_of_truth:                 # L5: compare against expected output (Phase 5)
        file: expected_output.json      # File in eval/source_of_truth/
        mandatory_facts:                # Must appear in agent output + tool results
          - "catalog.schema.table"
          - "sample_questions"
    metadata:
      category: happy_path             # For stratified splitting
      difficulty: easy
```

### `LevelResult` (returned by all levels and MCP tools)

```json
{
  "level": "static",
  "score": 0.75,
  "passed": true,
  "num_feedbacks": 18,
  "feedbacks": [
    {
      "name": "static/self_contained",
      "value": "pass",
      "rationale": "Score: 8/10. All APIs documented with parameters.",
      "source": "LLM_JUDGE"
    }
  ],
  "metadata": {
    "overall_score": 7.5,
    "criteria": {"self_contained": 8, "no_conflicts": 9, "...": "..."},
    "recommendations": ["Add error handling for X"]
  }
}
```

### `~/.dse/config.yaml` (saved workspace config)

```yaml
default_profile: e2-demo-field-eng
profiles:
  e2-demo-field-eng:
    profile: e2-demo-field-eng
    host: https://e2-demo-field-eng.cloud.databricks.com
    catalog: ac_demo
    schema: dc_assistant
    warehouse_id: 01370556fad60fda
    experiment_path: /Users/you@databricks.com/GenAI/skill-evals
```
