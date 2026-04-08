"""LLM-powered generation of ground_truth.yaml, thinking_instructions.md, and output_instructions.md.

Takes a SkillAnalysis (+ optional UsageExamples) and calls the Databricks
Foundation Model API to produce complete evaluation config files.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .skill_analyzer import SkillAnalysis
from .usage_scanner import UsageExample

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Output from test case generation."""

    ground_truth: dict[str, Any]
    thinking_instructions: str
    output_instructions: str
    review_questions: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_GROUND_TRUTH_PROMPT = """You are generating evaluation test cases for a Claude Code skill.
Your output will be used in a testing framework that evaluates whether an AI agent can
correctly follow the skill's instructions.

## Skill Analysis
{skill_analysis}

## Real Usage Examples
{usage_context}

## Ground Truth YAML Schema

Each test case has this structure:
```yaml
- id: unique_snake_case_id
  inputs:
    prompt: "Natural language user request"
  expectations:
    expected_facts:
      - "string that must appear in the response"
    expected_patterns:
      - pattern: "regex_pattern"
        min_count: 1
        description: "What this checks"
    assertions:
      - "Behavioral assertion evaluated by an LLM judge"
    guidelines:
      - "Soft quality guideline"
    trace_expectations:
      required_tools: []     # MCP tools that MUST be called (use [] for non-MCP skills)
      banned_tools: []
      tool_limits:
        Bash: 15             # Max allowed calls per tool
  metadata:
    category: "happy_path"   # or "edge_case" or "error_recovery"
    difficulty: "easy"       # or "medium" or "hard"
```

## Generation Rules

1. Generate exactly {num_cases} test cases with this distribution:
   - ~40% happy_path: Core workflows and common usage
   - ~30% edge_case: Boundary conditions, sentinel values, single vs batch
   - ~30% error_recovery: Auth failures, missing deps, script errors
2. For skills WITHOUT MCP tools, leave required_tools and banned_tools empty.
   Focus expected_patterns on Bash/script invocation patterns.
3. Set tool_limits with 2-3x buffer over the minimum expected calls.
   A typical workflow with 3 scripts needs at least Bash: 15.
4. Write assertions that test BEHAVIOR ("The agent runs X before Y")
   not just pattern matching ("Response contains X").
5. Use realistic, natural-language prompts — not robotic instructions.
6. When usage examples are provided, base happy_path prompts on actual user phrasing.
7. Each test case ID must be unique and descriptive (snake_case).
8. expected_facts should be literal strings (script names, flags, config values)
   that MUST appear in the agent's output.
9. Do NOT include asset_verification or source_of_truth sections — those are
   for MCP-based resource creation skills only.

## Output Format

Return ONLY valid YAML. No markdown fences, no commentary. The YAML must start
with `metadata:` and contain a `test_cases:` list.

Begin:
"""

_INSTRUCTIONS_PROMPT = """You are writing evaluation criteria for a Claude Code skill evaluator.
Given the skill analysis and generated test cases below, produce TWO markdown documents.

## Skill Analysis
{skill_analysis}

## Generated Test Cases (summary)
{test_case_summary}

## Document 1: thinking_instructions.md

Write criteria for evaluating an AI agent's REASONING while executing this skill.
Structure with these exact headings:

### Efficiency
- Expected tool call counts for common workflows
- Which tools should be preferred (e.g., grep over multiple Read calls)
- Anti-patterns to penalize (e.g., reading output line by line)

### Recovery
- How the agent should handle errors from each script/tool
- Whether to retry, skip, or abort on specific failures
- Error cascading rules (e.g., "if sync fails, don't proceed to summarize")

### Completeness
- The minimum set of steps that must be performed
- Required flags and parameters for each script/tool call
- What the final report must include

## Document 2: output_instructions.md

Write criteria for evaluating the QUALITY of the agent's final output.
Structure with these exact headings:

### Expected Artifacts
- What the agent should produce at the end (reports, summaries, etc.)

### Response Quality
- Formatting and content expectations for any generated text
- Specificity requirements (mention filenames, IDs, counts by name)

### Script Usage
- Correct invocation patterns for all scripts/tools
- Required flags and parameters
- Ordering constraints

## Output Format

Return a JSON object with two keys:
- "thinking_instructions": the full markdown content for thinking_instructions.md
- "output_instructions": the full markdown content for output_instructions.md

Return ONLY the JSON object, no markdown fences.
"""


def generate_test_cases(
    analysis: SkillAnalysis,
    usage_examples: list[UsageExample] | None = None,
    num_cases: int = 8,
    model: str | None = None,
) -> GenerationResult:
    """Generate complete evaluation config using an LLM.

    Args:
        analysis: Parsed skill analysis from skill_analyzer.
        usage_examples: Optional real usage examples from usage_scanner.
        num_cases: Target number of test cases.
        model: LLM model override.

    Returns:
        GenerationResult with ground_truth dict, thinking/output instructions,
        and review questions.
    """
    from ..grading.llm_backend import completion_with_fallback

    judge_model = model or "databricks/databricks-claude-opus-4-6"

    # Build context
    skill_context = analysis.to_prompt_context()

    usage_context = "No usage history available — generate from skill definition only."
    if usage_examples:
        usage_lines = [f"\n{i+1}. {ex.to_prompt_context()}" for i, ex in enumerate(usage_examples)]
        usage_context = f"Found {len(usage_examples)} real usage examples:\n" + "\n".join(usage_lines)

    # --- Step 1: Generate ground_truth.yaml ---
    logger.info("Generating ground_truth.yaml (%d test cases)...", num_cases)

    prompt = _GROUND_TRUTH_PROMPT.format(
        skill_analysis=skill_context,
        usage_context=usage_context,
        num_cases=num_cases,
    )

    response = completion_with_fallback(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    gt_text = response.choices[0].message.content.strip()
    ground_truth = _parse_yaml_response(gt_text, analysis.name)

    # --- Step 2: Generate thinking + output instructions ---
    logger.info("Generating thinking_instructions.md and output_instructions.md...")

    test_case_summary = _summarize_test_cases(ground_truth)

    instructions_prompt = _INSTRUCTIONS_PROMPT.format(
        skill_analysis=skill_context,
        test_case_summary=test_case_summary,
    )

    instructions_response = completion_with_fallback(
        model=judge_model,
        messages=[{"role": "user", "content": instructions_prompt}],
        temperature=0.2,
    )

    instructions_text = instructions_response.choices[0].message.content.strip()
    thinking_md, output_md = _parse_instructions_response(instructions_text, analysis.name)

    # --- Step 3: Build review questions ---
    review_questions = _build_review_questions(ground_truth, analysis)

    return GenerationResult(
        ground_truth=ground_truth,
        thinking_instructions=thinking_md,
        output_instructions=output_md,
        review_questions=review_questions,
    )


def write_generated_files(
    eval_dir: Path,
    result: GenerationResult,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write generation results to the eval directory.

    If ground_truth.yaml already exists and overwrite is False,
    writes to generated_* prefixed files instead.

    Returns dict mapping file type to path written.
    """
    eval_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    gt_path = eval_dir / "ground_truth.yaml"
    if gt_path.exists() and not overwrite:
        gt_path = eval_dir / "generated_ground_truth.yaml"

    gt_path.write_text(yaml.dump(result.ground_truth, default_flow_style=False, sort_keys=False))
    written["ground_truth"] = gt_path

    thinking_path = eval_dir / "thinking_instructions.md"
    if thinking_path.exists() and not overwrite:
        thinking_path = eval_dir / "generated_thinking_instructions.md"
    thinking_path.write_text(result.thinking_instructions)
    written["thinking_instructions"] = thinking_path

    output_path = eval_dir / "output_instructions.md"
    if output_path.exists() and not overwrite:
        output_path = eval_dir / "generated_output_instructions.md"
    output_path.write_text(result.output_instructions)
    written["output_instructions"] = output_path

    # Also write source_of_truth dir if missing
    sot_dir = eval_dir / "source_of_truth"
    sot_dir.mkdir(exist_ok=True)

    return written


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _parse_yaml_response(text: str, skill_name: str) -> dict[str, Any]:
    """Parse YAML from LLM response, stripping markdown fences if present."""
    # Strip markdown code fences
    text = re.sub(r"^```\w*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```$", "", text, flags=re.MULTILINE)
    text = text.strip()

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        logger.warning("Failed to parse generated YAML: %s", e)
        # Return a minimal valid structure
        return {
            "metadata": {"skill_name": skill_name, "version": "0.1.0"},
            "test_cases": [],
        }

    # Validate structure
    if not isinstance(data, dict):
        data = {"metadata": {"skill_name": skill_name, "version": "0.1.0"}, "test_cases": []}

    if "metadata" not in data:
        data["metadata"] = {"skill_name": skill_name, "version": "0.1.0"}

    if "test_cases" not in data or not isinstance(data["test_cases"], list):
        data["test_cases"] = []

    return data


def _parse_instructions_response(text: str, skill_name: str) -> tuple[str, str]:
    """Parse thinking and output instructions from LLM JSON response."""
    # Strip markdown fences
    text = re.sub(r"^```\w*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```$", "", text, flags=re.MULTILINE)
    text = text.strip()

    try:
        data = json.loads(text)
        thinking = data.get("thinking_instructions", "")
        output = data.get("output_instructions", "")
        if thinking and output:
            return thinking, output
    except (json.JSONDecodeError, AttributeError):
        pass

    # Fallback: return minimal templates
    logger.warning("Could not parse instructions JSON — using minimal templates")
    thinking = f"# Thinking Evaluation Criteria for {skill_name}\n\n## Efficiency\n- Evaluate tool call efficiency\n\n## Recovery\n- Evaluate error handling\n\n## Completeness\n- Evaluate step completion\n"
    output = f"# Output Evaluation Criteria for {skill_name}\n\n## Expected Artifacts\n- Evaluate output completeness\n\n## Response Quality\n- Evaluate specificity and accuracy\n\n## Script Usage\n- Evaluate correct invocation patterns\n"
    return thinking, output


def _summarize_test_cases(ground_truth: dict[str, Any]) -> str:
    """Build a brief summary of generated test cases for the instructions prompt."""
    lines = []
    for tc in ground_truth.get("test_cases", []):
        tc_id = tc.get("id", "unknown")
        prompt = tc.get("inputs", {}).get("prompt", "")[:80]
        category = tc.get("metadata", {}).get("category", "unknown")
        lines.append(f"- [{category}] {tc_id}: \"{prompt}\"")
    return "\n".join(lines) or "No test cases generated."


def _build_review_questions(ground_truth: dict[str, Any], analysis: SkillAnalysis) -> list[str]:
    """Generate review questions for the user based on what the LLM was uncertain about."""
    questions = []

    test_cases = ground_truth.get("test_cases", [])
    if not test_cases:
        questions.append("No test cases were generated. Is the SKILL.md complete enough?")
        return questions

    # Check tool limit calibration
    for tc in test_cases:
        trace = tc.get("expectations", {}).get("trace_expectations", {})
        limits = trace.get("tool_limits", {})
        bash_limit = limits.get("Bash", 0)
        if bash_limit > 0:
            questions.append(
                f"Test '{tc['id']}' sets Bash limit to {bash_limit}. "
                f"Is this enough for the workflow? (Set 2-3x the minimum expected calls)"
            )
            break  # Only ask once about limits

    # Check if error recovery cases make sense
    error_cases = [tc for tc in test_cases if tc.get("metadata", {}).get("category") == "error_recovery"]
    if error_cases and analysis.error_scenarios:
        questions.append(
            f"Generated {len(error_cases)} error recovery test case(s). "
            f"The SKILL.md documents {len(analysis.error_scenarios)} error scenarios. "
            f"Are the right failures being tested?"
        )

    # Check for missing coverage
    if analysis.steps and len(test_cases) < len(analysis.steps):
        questions.append(
            f"The skill has {len(analysis.steps)} workflow steps but only "
            f"{len(test_cases)} test cases. Should any steps get dedicated test coverage?"
        )

    # Check single vs batch if applicable
    has_single = any("single" in tc.get("id", "").lower() or "current" in tc.get("inputs", {}).get("prompt", "").lower() for tc in test_cases)
    has_batch = any("all" in tc.get("id", "").lower() or "--all" in tc.get("inputs", {}).get("prompt", "").lower() for tc in test_cases)
    if analysis.cli_flags and "--all" in analysis.cli_flags and "--session" in analysis.cli_flags:
        if not (has_single and has_batch):
            questions.append(
                "The skill supports both --all (batch) and --session (single) modes. "
                "Are both covered in the test cases?"
            )

    return questions
