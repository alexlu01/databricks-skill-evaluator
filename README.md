# databricks-skill-evaluator

Evaluate and optimize [Claude Code skills](https://docs.anthropic.com/en/docs/agents-and-tools/agent-skills) against real Databricks workspaces. Tests whether a skill actually improves agent behavior using a 5-level testing pyramid, with results logged to Databricks MLflow.

## Directory Structure

This repo uses a standard layout. Everything has a designated place:

```
databricks-skill-evaluator/
  skills/                        # YOUR SKILLS GO HERE
    my-skill/                    # Each skill is its own folder
      SKILL.md                   # Required: the skill file
      *.md                       # Optional: reference files
      eval/                      # Created by `dse init` (test config)
  mcps/                          # MCP SERVER REPOS GO HERE
    databricks-mcp-server/       # Clone MCP server repos into this folder
    databricks-tools-core/       # Supporting libraries go here too
  .mcp.json                      # MCP config (points to mcps/)
  src/skill_evaluator/           # Framework source (don't modify)
  skill-example/                 # Reference template (read-only)
```

**Rules:**
- Put skills in `skills/`. One folder per skill. Each must contain a `SKILL.md`.
- Put MCP server repos in `mcps/`. The `.mcp.json` at the repo root references them.
- Don't create subfolders inside `skills/my-skill/` except `eval/` (created by `dse init`).
- Don't put skills or MCP repos anywhere else in the repo.

## Setup (Step by Step)

### Step 1: Clone and install

```bash
git clone <this-repo-url>
cd databricks-skill-evaluator
pip install -e .
```

Verify the CLI is installed:

```bash
dse --help
```

### Step 2: Set up MCP servers (required for agent-based evaluation)

If your skill uses MCP tools (e.g., Databricks tools like `create_or_update_genie`), you need the MCP server installed. Clone the repos into `mcps/`:

```bash
# Clone into the mcps/ directory (NOT the repo root)
git clone <databricks-mcp-server-url> mcps/databricks-mcp-server
git clone <databricks-tools-core-url> mcps/databricks-tools-core

# Install them
./setup.sh --with-mcp
```

This installs the MCP server packages so the evaluator can spawn agents that call MCP tools.

**If your skill does NOT use MCP tools**, skip this step entirely.

### Step 3: Authenticate with Databricks

```bash
dse auth --profile <your-databricks-profile> --catalog main --schema skill_test
```

This saves your workspace config to `~/.dse/config.yaml`. The `--profile` must match a profile in your `~/.databrickscfg` file.

If you don't have a Databricks profile yet:

```bash
databricks auth login --host https://your-workspace.cloud.databricks.com
```

### Step 4: Add your skill

Copy your skill folder into `skills/`:

```bash
cp -r /path/to/my-skill skills/my-skill
```

Your skill folder must contain a `SKILL.md` with YAML frontmatter:

```yaml
---
name: my-skill
description: "What this skill does and when to use it"
---

# My Skill

Instructions for the agent...
```

Verify it's detected:

```bash
dse list
```

You should see:

```
Available skills:
  my-skill                       [needs init]
```

### Step 5: Initialize evaluation config

```bash
dse init my-skill
```

This creates `skills/my-skill/eval/` with template files:

```
skills/my-skill/eval/
  tests/                      # User-provided pytest tests
    conftest.py               # Shared fixtures (Databricks client, env vars)
    test_unit.py              # Unit tests (L1) — no external deps
    test_integration.py       # Integration tests (L2) — require Databricks
  ground_truth.yaml           # Test cases — prompts + expected outputs (L4/L5)
  manifest.yaml               # Scorer config
  thinking_instructions.md    # What good reasoning looks like
  output_instructions.md      # What correct output looks like
```

### Step 6: Generate test cases (recommended)

Auto-generate `ground_truth.yaml` + instruction files from your SKILL.md instead of writing them by hand:

```bash
dse generate my-skill                          # Generate from SKILL.md
dse generate my-skill --from-usage             # Also mine real session history
dse generate my-skill --no-review              # Skip interactive review (CI use)
dse review my-skill                            # Review previously generated drafts
```

By default, `dse generate` launches an interactive review where you approve, edit, or remove each test case before it's finalized. **When running inside Claude Code, Claude must surface each generated test case for the user to review — not auto-approve or summarize.** If interactive prompts aren't possible, Claude should instruct the user to run the command via `!` prefix.

### Step 7: Write additional tests (optional)

If `dse generate` covered your needs, skip to Step 8. Otherwise, manually write or refine tests:

**Unit tests** (`eval/tests/test_unit.py`): These run at L1. Write standard pytest tests that validate your skill structure, content, and code examples. No external services needed.

**Integration tests** (`eval/tests/test_integration.py`): These run at L2. Mark them with `@pytest.mark.integration`. They receive Databricks credentials as environment variables (`DATABRICKS_HOST`, `TEST_CATALOG`, `TEST_SCHEMA`, `WAREHOUSE_ID`) and can use the `workspace_client` fixture from `conftest.py` to verify resources exist, connectivity works, etc.

If no test files exist, L1/L2 skip the pytest step and continue with built-in checks (syntax validation, MCP tool references, connectivity).

**Ground truth** (`eval/ground_truth.yaml`): For agent-based levels (L4/L5). If you didn't use `dse generate`, replace the TODO placeholders with real test cases:

```yaml
test_cases:
  - id: basic_usage
    inputs:
      prompt: "Create a dashboard showing sales by region"
    expectations:
      expected_facts:
        - "sales"
        - "region"
      assertions:
        - "The agent creates a dashboard with regional sales data"
      expected_patterns:
        - pattern: "create_or_update_dashboard"
          min_count: 1
          description: "Must call the create dashboard tool"
      trace_expectations:
        required_tools:
          - mcp__databricks__create_or_update_dashboard
```

Also edit:
- `thinking_instructions.md` — describe what good reasoning looks like for your skill
- `output_instructions.md` — describe what correct output looks like

See [skill-example/](skill-example/) for a complete annotated template.

### Step 8: Run evaluation

**Preferred: Let Claude Code run it.** Just ask Claude Code to evaluate your skill — it has access to the skill-evaluator MCP tools and will orchestrate the evaluation for you, choosing the right levels and options automatically. For example:

> "Evaluate my-skill using @SKILL.md at all levels"

Claude Code will call the appropriate `dse` commands, monitor progress, and surface results directly in the conversation.

**CLI reference** (if you prefer to run manually):

Quick eval (seconds, no agent needed):

```bash
dse evaluate my-skill --levels unit,static
```

Full eval (minutes, runs real Claude agents against Databricks):

```bash
dse evaluate my-skill --levels all
```

You don't need `--mcp-json` — the evaluator automatically uses the `.mcp.json` at the repo root.

### Step 9: Review results

Every evaluation generates:
- `skills/my-skill/eval/report.html` — visual report with per-check details
- `skills/my-skill/eval/evaluation_results.json` — machine-readable results
- An MLflow run in your configured experiment

## Evaluation Levels

Levels run in cost order. L1, L2, and L3 are fast gates; L4/L5 are agent-based.

| Level | Name | What It Tests | Needs Agent? | Time |
|-------|------|---------------|-------------|------|
| L1 | [**Unit Tests**](TECHNICAL.md#level-1-unit-tests) | User-provided unit tests from `eval/tests/` + built-in syntax validation, MCP tool checks, markdown links | No | Seconds |
| L2 | [**Integration**](TECHNICAL.md#level-2-integration-tests) | User-provided integration tests from `eval/tests/` (marked `@pytest.mark.integration`) + connectivity checks | No | Seconds |
| L3 | [**Static Eval**](TECHNICAL.md#level-3-static-eval) | LLM judge scores SKILL.md on 10+ quality dimensions + optional end-to-end MCP tool verification | No | ~30s |
| L4 | [**Thinking**](TECHNICAL.md#level-4-thinking-eval) | Evaluates agent reasoning quality — efficiency, clarity, recovery, completeness | Yes | Minutes |
| L5 | [**Output**](TECHNICAL.md#level-5-output-eval) | Controlled experiment: WITH vs WITHOUT skill comparison, asset verification, source-of-truth | Yes | Minutes |

### L1: Unit Tests ([details](TECHNICAL.md#level-1-unit-tests))

Runs user-provided pytest unit tests from `eval/tests/` (excluding `@pytest.mark.integration` tests). Also validates code block syntax (`ast.parse`, SQL, YAML), checks MCP tool references, and verifies markdown links. If no user tests exist, skips to built-in checks.

### L2: Integration Tests ([details](TECHNICAL.md#level-2-integration-tests))

Runs user-provided pytest integration tests from `eval/tests/` marked with `@pytest.mark.integration`. Databricks credentials are injected as environment variables (`DATABRICKS_HOST`, `TEST_CATALOG`, `WAREHOUSE_ID`, etc.). Also performs built-in connectivity checks (workspace reachable, MCP tools resolvable). If no user tests exist, skips the pytest step and continues.

### L3: Static Eval ([details](TECHNICAL.md#level-3-static-eval))

An LLM judge evaluates the SKILL.md across 10 quality dimensions: self-contained, no conflicts, security, LLM-navigable structure, actionable instructions, scoped clearly, tool accuracy, examples valid, error handling, no hallucination triggers. Optionally verifies MCP tools end-to-end against Databricks (configure `mcp_e2e_probes` in `manifest.yaml`).

### L4: Thinking Eval ([details](TECHNICAL.md#level-4-thinking-eval))

Evaluates HOW the agent reasons: efficiency (minimum tool calls?), clarity (confusion or backtracking?), recovery (error handling?), completeness (all steps finished?).

### L5: Output Eval (WITH vs WITHOUT) ([details](TECHNICAL.md#level-5-output-eval))

The core controlled experiment. Each test case runs WITH the skill and WITHOUT it, then assertions are classified:

- **POSITIVE**: WITH passes, WITHOUT fails — skill taught something useful
- **REGRESSION**: WITH fails, WITHOUT passes — skill confused the agent
- **NEEDS_SKILL**: Both fail — skill doesn't cover this yet
- **NEUTRAL**: Both pass — agent already knows this

## CLI Reference

```bash
dse list                                    # Show available skills
dse auth --profile <name>                   # Authenticate with Databricks
dse init <skill>                            # Create eval config templates
dse generate <skill>                        # Auto-generate test cases from SKILL.md
dse review <skill>                          # Interactive review of generated test cases
dse evaluate <skill> --levels <levels>      # Run evaluation
dse optimize <skill> --preset <preset>      # Optimize SKILL.md (GEPA)
dse setup --profile <name>                  # Register MCP server in Claude Code
```

`<skill>` can be a name (looked up in `skills/`) or a path (e.g., `./my-skill`).

### Key flags for `dse evaluate`

| Flag | Purpose | Default |
|------|---------|---------|
| `--levels` | Comma-separated: unit, static, integration, thinking, output, all | `unit,static` |
| `--mcp-json` | Path to `.mcp.json` | Repo root `.mcp.json` |
| `--profile` | Databricks config profile | Saved config |
| `--experiment` | MLflow experiment path | `/Shared/skill-evals` |
| `--agent-model` | Claude model override | Default |
| `--agent-timeout` | Agent timeout in seconds | No timeout |
| `--suggest-improvements` | Generate improvement suggestions | Off |
| `--compare-baseline` | MLflow run ID to compare against | None |

## Iterative Improvement

1. **Run eval** — review the HTML report
2. **Read failure rationales** — each feedback explains WHY it failed
3. **Fix the SKILL.md** — use rationales to make targeted edits
4. **Rerun** — verify improvements
5. **Compare in MLflow** — track scores across runs

Write your `ground_truth.yaml` assertions BEFORE polishing the skill. The assertions define the specification. Then iterate on the SKILL.md until the judges pass.

## Scoring ([formula details](TECHNICAL.md#scoring-formulas))

| Level | Pass Threshold | Formula |
|-------|---------------|---------|
| L1: Unit Tests | >= 50% | passed_checks / total_checks (syntax + user unit tests) |
| L2: Integration | >= 50% | passed_checks / total_checks (connectivity + user integration tests) |
| L3: Static | >= 50% | (mean_dimension / 10) * coverage_factor (+ optional MCP e2e) |
| L4: Thinking | >= 50% | mean(dimension_scores) / 5 |
| L5: Output | >= 50% | 50% response + 30% assets + 20% source_of_truth |
| Composite | — | mean(all level scores) |

## Troubleshooting

| Error | Fix |
|-------|-----|
| `dse: command not found` | Run `pip install -e .` from the repo root |
| "No ~/.databrickscfg found" | Run `databricks auth login --host <URL>` |
| "Profile not found" | Check `~/.databrickscfg` for available profile names |
| "No SKILL.md found" | Make sure your skill folder has a `SKILL.md` at the top level |
| "No test cases in ground_truth.yaml" | Run `dse init <skill>`, then fill in the TODOs |
| "No such tool available: mcp__*" | MCP server not installed. Run `./setup.sh --with-mcp` |
| `dse list` shows nothing | Copy your skill folder into `skills/` |
| Agent timeout | Increase `--agent-timeout` or simplify test cases |

## Project Structure

```
src/skill_evaluator/
  cli.py                     # Click CLI (dse command)
  paths.py                   # Standard directory paths (skills/, mcps/)
  orchestrator.py            # Suite runner
  auth.py                    # Databricks auth + ~/.dse/config.yaml
  skill_discovery.py         # Parse SKILL.md frontmatter + references
  mcp_resolver.py            # Resolve .mcp.json for agent execution
  test_instructions.py       # Load eval/ config
  core/                      # Config, dataset, trace models
  levels/                    # L1-L5 evaluation implementations
  grading/                   # Semantic grader, LLM backend
  scorers/                   # Deterministic + LLM-based scorers
  generate/                  # Auto-generate test cases (dse generate)
    skill_analyzer.py        #   Deterministic SKILL.md parser
    usage_scanner.py         #   Session JSONL scanner for real usage
    test_case_generator.py   #   LLM-powered test case generation
    reviewer.py              #   Interactive review/interview panel
  optimize/                  # GEPA optimization
  reporting/                 # HTML report generator
```

## Full Documentation

- [skill-example/](skill-example/) — Ready-to-copy template with annotated files
- [example.md](example.md) — End-to-end walkthrough with the databricks-genie skill
- [TECHNICAL.md](TECHNICAL.md) — Deep dive into scoring formulas, grading pipeline, MLflow integration

## License

MIT
