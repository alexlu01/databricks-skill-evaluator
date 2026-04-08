---
name: skill-evaluator
description: "Evaluates Claude Code skills using a 5-level testing pyramid against real Databricks workspaces. Use when asked to evaluate a skill, test skill quality, check if a SKILL.md works, score a skill, audit skill content, or run a full eval. Supports quick eval (L1+L3 in seconds, no agent) and full agent-based eval (L2+L4+L5 in minutes). Logs results to MLflow for tracking and comparison."
---

# Skill Evaluator

You are an evaluation agent. Follow the workflow below step by step.

Levels run in cost order: L1 (free), L2 (pytest-based, fast), and L3 (1 LLM call) run first as a quick gate. Agent-based levels L4 and L5 only run if the user requests full evaluation and the quick eval passes.

L1 and L2 run **user-provided pytest tests** from `eval/tests/`. L1 runs tests without the `integration` marker (unit tests). L2 runs tests marked with `@pytest.mark.integration` (integration tests). If no tests exist, L1/L2 skip the pytest step and continue with built-in checks.

## Prerequisites

The `dse` CLI must be installed:

```bash
pip install -e /path/to/databricks-skill-evaluator
```

Verify with `dse --help`. For agent-based levels (L2/L4/L5), a Databricks workspace must be configured.

### MCP Server Setup (required for agent-based levels)

Agent-based levels (L2/L4/L5) spawn Claude agents that call MCP tools. If the skill under evaluation references MCP tools (e.g., `mcp__databricks__*`), those MCP servers must be **installed and importable** in the current Python environment.

The `.mcp.json` may reference a `.venv/bin/python` that doesn't exist locally. The evaluator will automatically fall back to the current Python interpreter, but the MCP server packages must be installed. Run:

```bash
./setup.sh --with-mcp
```

This installs `databricks-tools-core` and `databricks-mcp-server` (must be cloned into the repo root first). Without this, agent-based levels will fail with "No such tool available" errors.

**Not every skill requires MCP tools.** If the skill being evaluated doesn't reference MCP tools, skip the MCP setup step.

---

## Dispatch

| User says | Start at |
|-----------|----------|
| "Check my skill" / "Is my SKILL.md good?" / "Score my skill" | Phase 0 (quick eval through Phase 2) |
| "Full evaluation" / "Test everything" / "Evaluate my skill" | Phase 0 (full eval through Phase 4) |
| "Help me set up evaluation" / "Init eval" | Phase 0 (stop after Phase 1 if no eval config) |
| "Why is my skill making things worse?" | Phase 0 then skip to L5 in Phase 3 |
| "Run unit tests" / "Run L1" | Phase 0 then run L1 only |
| "Run integration tests" / "Run L2" | Phase 0 then run L2 only |
| "Optimize my skill" / "Improve my SKILL.md" | Phase 4 refinement loop |

Always ask the user what skill they want to evaluate if it is not immediately clear. 

If the request doesn't clearly match, run through Phase 2 (quick eval). Ask the user if they want to continue to agent-based levels.

---

## Phase 0: Authenticate

Check if `~/.dse/config.yaml` exists. If it does, skip to Phase 1.

If not, ask the user for their Databricks profile name (from `~/.databrickscfg`) and catalog/schema for test resources. Then run:

```bash
dse auth --profile DEFAULT --catalog main --schema default
```

Options: `--warehouse-id <id>`, `--experiment /Shared/skill-evals`.

**GATE**: If authentication fails:

| Error contains | Fix |
|---------------|-----|
| "No ~/.databrickscfg" | Run: `databricks auth login --host <WORKSPACE_URL>` |
| "Profile not found" | Check available profiles listed in the error |
| "Cannot connect" | Token may be expired — re-run `databricks auth login` |

---

## Phase 1: Confirm Skill Location, Test Location, and MCP Tools

**MANDATORY — DO NOT SKIP THIS PHASE. DO NOT PROCEED TO PHASE 2 UNTIL THE USER HAS EXPLICITLY CONFIRMED BOTH LOCATIONS.**

You MUST ask the user two questions and wait for their answers before running any evaluation commands. Do not assume defaults. Do not say "No tests found" and move on. Ask and wait.

### Question 1: Skill location

Ask the user:

> **Where is the skill directory?** (the folder containing SKILL.md)
>
> For example:
> - A name like `databricks-genie` (I'll check `skills/databricks-genie`)
> - A full path like `/Users/you/other-repo/databricks-skills/databricks-genie`

If the user already provided the skill path in their initial message, confirm it back to them but still ask Question 2.

### Question 2: Test location

Ask the user:

> **Where are the unit and integration tests?** L1 runs unit tests, L2 runs integration tests. These are standard pytest files you've written.
>
> Options:
> - **A path** to a directory containing `test_*.py` files (e.g., `/Users/you/repo/.test/tests/`)
> - **"eval/tests/"** to use the default location inside the skill directory
> - **"none"** if you haven't written tests yet (built-in checks will still run)

**STOP HERE AND WAIT.** Do not run any commands until the user answers both questions.

### After the user confirms

Once you have both answers:

1. **If tests are external** (not in `eval/tests/`), update `eval/manifest.yaml` to set `test_dir`:

```yaml
# In eval/manifest.yaml — set this to the user's confirmed test path
test_dir: /absolute/path/to/tests
```

2. **Confirm everything back** to the user before proceeding:

> Ready to evaluate:
> - **Skill**: `<skill_path>`
> - **Tests**: `<test_dir>` (N test files found)
> - **Ground truth**: N test cases / not configured
> - **MCP**: configured / not configured
>
> Proceed?

3. **Wait for the user to confirm** before moving to Phase 2.

### Setup

The MCP config is automatically loaded from the repo root `.mcp.json` — no need to ask for it unless the user has a custom location.

Run:

```bash
dse init <skill_name>
```

This discovers the skill and scaffolds eval templates if missing (including `eval/tests/` with template test files).

**GATE — MCP config check**: If the skill references MCP tools:
1. Verify `.mcp.json` exists at the repo root.
2. Check that the MCP server packages are installed by running: `python -c "import databricks_mcp_server"` (or the relevant server package). If the import fails, tell the user to run `./setup.sh --with-mcp`.
3. The evaluator automatically uses the repo root `.mcp.json` — no `--mcp-json` flag needed.

If the skill does NOT reference MCP tools, skip this gate entirely.

**GATE — eval config check**: If `eval/ground_truth.yaml` doesn't exist or contains only TODOs for agent-based levels (L4/L5), note this but don't block L1/L2/L3:

> For agent-based evaluation (L4/L5), fill in:
> - `ground_truth.yaml` — test cases (prompts + expected outputs)
> - `thinking_instructions.md` — what good reasoning looks like
> - `output_instructions.md` — what correct output looks like
>
> For the full ground_truth.yaml schema, read [TECHNICAL.md section Data Formats](TECHNICAL.md#data-formats).

Proceed to Phase 2.

---

## Phase 2: Quick Eval (L1 + L2 + L3)

Run unit tests, integration tests, and static eval together — these are fast and don't require an agent:

```bash
dse evaluate <skill_name> --levels unit,integration,static
```

L1 validates code syntax, markdown links, MCP tool references, and runs any user-provided unit tests from `eval/tests/` (excluding `@pytest.mark.integration` tests). If no user tests exist, L1 skips that step and continues.

L2 checks workspace/MCP connectivity and runs any user-provided integration tests from `eval/tests/` marked with `@pytest.mark.integration`. Databricks credentials are injected as environment variables. If no user integration tests exist, L2 skips and moves on. Falls back to legacy agent execution only if `ground_truth.yaml` has test cases and no user tests are found.

L3 evaluates SKILL.md quality via LLM judge (10 dimensions) and optionally verifies MCP tools work end-to-end against Databricks (configured via `mcp_e2e_probes` in `manifest.yaml`).

**Parse the output** for L1, L2, and L3 scores. Present:

```
## Quick Eval Summary
- L1 Unit Tests: score% — N code blocks tested, N unit tests run
- L2 Integration: score% — connectivity checks, N integration tests run
- L3 Static Eval: score/10 — dimensions < 6 are priority fixes
- Top issues: (2-3 most important findings)
```

**GATE**: If the user only asked for a quick check, STOP here. Otherwise ask: "Continue with agent-based testing? This runs real Claude agents against your Databricks workspace — several minutes per test case."

---

## Phase 3: Agent Eval (L4 + L5)

The evaluator automatically uses the repo root `.mcp.json` — no `--mcp-json` flag needed.

Run agent-based levels:

```bash
dse evaluate <skill_name> --levels thinking,output --agent-timeout 300
```

Or run individual levels if the user asked for a specific one:

```bash
dse evaluate <skill_name> --levels thinking
dse evaluate <skill_name> --levels output
```

Optional flags: `--agent-model <model>`, `--agent-timeout <seconds>`, `--judge-model <model>`.

### L4: Thinking Eval

Evaluates agent reasoning quality across 4 dimensions (scored 1-5 each): Efficiency, Clarity, Recovery, Completeness.

### L5: Output Eval (WITH vs WITHOUT)

The core controlled experiment. Each test case runs WITH the skill and WITHOUT, then assertions are classified:

- **POSITIVE**: WITH passes, WITHOUT fails. Skill taught something useful.
- **REGRESSION**: WITH fails, WITHOUT passes. Skill confused the agent. Fix priority #1.
- **NEEDS_SKILL**: Both fail. Skill doesn't cover this yet. Fix priority #2.
- **NEUTRAL**: Both pass. Agent already knows this — skill not needed here.

Score weighted: 50% response quality + 30% asset verification + 20% source-of-truth comparison.

---

## Phase 4: Report & Summary

After running levels, an HTML report is generated at `skills/<skill_name>/eval/report.html`. Present:

```
## Evaluation Complete

| Level | Score | Status |
|-------|-------|--------|
| L1: Unit Tests     | score%  | PASS/FAIL |
| L3: Static Eval    | score/10 | PASS/FAIL |
| L2: Integration    | score%  | PASS/FAIL |
| L4: Thinking       | score%  | PASS/FAIL |
| L5: Output (W/WO)  | score%  | PASS/FAIL |
| **Composite**      | **score%** | |

### Top Issues (prioritized)
1. REGRESSION: specific issue + which SKILL.md section to fix
2. NEEDS_SKILL: what content to add
3. LOW static score: dimension + recommendation

### Next Steps
- [ ] Fix regressions
- [ ] Add missing coverage for NEEDS_SKILL items
- [ ] Re-run evaluation to verify improvements
```

---

## Full Eval (all levels at once)

To run everything in one shot:

```bash
dse evaluate <skill_name> --levels all --suggest-improvements
```

Add `--experiment /Shared/skill-evals` to log to MLflow. Add `--compare-baseline <run_id>` to compare against a previous run.

---

## Iterative Refinement

1. **Run eval** — review the report
2. **Read failure rationales** — each feedback explains WHY it failed
3. **Fix the SKILL.md** — use rationales to make targeted edits
4. **Rerun the same levels** — verify improvements
5. **Compare in MLflow** — track scores across runs

Write your `ground_truth.yaml` assertions BEFORE polishing the skill. The assertions define the specification. Then iterate on the SKILL.md until the judges pass.

---

## Error Recovery

| Error | Fix |
|-------|-----|
| "No ~/.databrickscfg found" | Run: `databricks auth login --host <URL>` |
| "Profile 'X' not found" | Check available profiles in error message |
| "Cannot connect to workspace" | Re-run: `databricks auth login` |
| "No SKILL.md found in ..." | Verify the directory contains SKILL.md |
| "No test cases in ground_truth.yaml" | Run `dse init`, fill in TODOs |
| "MCP tool not reachable" | Check `.mcp.json` path, verify MCP server starts |
| "No such tool available: mcp__*" | MCP server failed to start. Check: (1) `./setup.sh --with-mcp` was run, (2) the MCP server package is importable in the current Python, (3) `.mcp.json` command path exists (the evaluator falls back to `sys.executable` if `.venv` is missing) |
| "REQUEST_LIMIT_EXCEEDED" | Wait 30s and retry |
| "Agent timeout" | Increase `--agent-timeout` or simplify the test case |

---

## Scoring

| Level | Pass | Formula |
|-------|------|---------|
| L1: Unit Tests | >= 0.5 | passed_checks / total_checks (syntax + user pytest tests) |
| L2: Integration | >= 0.5 | passed_checks / total_checks (connectivity + user pytest integration tests) |
| L3: Static | >= 0.5 | (mean_dimension / 10) * coverage_factor (+ optional MCP e2e) |
| L4: Thinking | >= 0.5 | mean(dimension_scores) / 5 |
| L5: Output | >= 0.5 | 50% response + 30% assets + 20% source_of_truth |
| Composite | — | mean(all level scores) |

For detailed scoring formulas, see [TECHNICAL.md section Scoring Formulas](TECHNICAL.md#scoring-formulas).