"""Interactive review/interview panel for generated test cases.

Presents each generated test case to the user one at a time, collecting
approve/edit/remove decisions. Works in both standalone CLI mode (Click prompts)
and within Claude Code (where the prompts become part of the conversation).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click
import yaml

logger = logging.getLogger(__name__)


@dataclass
class ReviewResult:
    """Outcome of the interactive review."""

    approved: list[str] = field(default_factory=list)
    modified: dict[str, dict] = field(default_factory=dict)
    rejected: list[str] = field(default_factory=list)


def review_test_cases(
    eval_dir: Path,
    review_questions: list[str] | None = None,
) -> ReviewResult:
    """Interactive review of generated test cases.

    Reads ground_truth.yaml (or generated_ground_truth.yaml) from eval_dir,
    presents each test case, and collects user decisions.

    Args:
        eval_dir: Path to the eval/ directory containing YAML files.
        review_questions: Optional list of questions to ask before review.

    Returns:
        ReviewResult with approved/modified/rejected test case IDs.
    """
    # Find the generated YAML
    gt_path = eval_dir / "generated_ground_truth.yaml"
    if not gt_path.exists():
        gt_path = eval_dir / "ground_truth.yaml"
    if not gt_path.exists():
        click.echo("No ground_truth.yaml found to review.", err=True)
        return ReviewResult()

    with open(gt_path) as f:
        data = yaml.safe_load(f)

    test_cases: list[dict] = data.get("test_cases", [])
    if not test_cases:
        click.echo("No test cases found in the YAML file.", err=True)
        return ReviewResult()

    total = len(test_cases)
    click.echo(f"\n{'━' * 50}")
    click.echo(f"  REVIEW: {total} generated test cases")
    click.echo(f"{'━' * 50}\n")

    # Present review questions first if any
    if review_questions:
        click.echo(click.style("Questions to consider before reviewing:", bold=True))
        for i, q in enumerate(review_questions, 1):
            click.echo(f"  {i}. {q}")
        click.echo()
        click.pause("Press any key to begin reviewing test cases...")
        click.echo()

    result = ReviewResult()
    final_cases: list[dict] = []

    for i, tc in enumerate(test_cases):
        tc_id = tc.get("id", f"case_{i+1}")
        category = tc.get("metadata", {}).get("category", "unknown")
        difficulty = tc.get("metadata", {}).get("difficulty", "unknown")
        prompt = tc.get("inputs", {}).get("prompt", "(no prompt)")
        expectations = tc.get("expectations", {})

        # Display the test case
        click.echo(f"{'━' * 50}")
        click.echo(click.style(f"  Test Case {i+1}/{total}: {tc_id}", bold=True))
        click.echo(f"  Category: {category} | Difficulty: {difficulty}")
        click.echo(f"{'━' * 50}")
        click.echo()
        click.echo(f"  Prompt: \"{prompt}\"")
        click.echo()

        # Show expected patterns
        patterns = expectations.get("expected_patterns", [])
        if patterns:
            click.echo("  Expected patterns:")
            for p in patterns:
                pat = p.get("pattern", "")
                desc = p.get("description", "")
                min_c = p.get("min_count", 1)
                click.echo(f"    ✓ {pat} (≥{min_c}x) — {desc}")
            click.echo()

        # Show expected facts
        facts = expectations.get("expected_facts", [])
        if facts:
            click.echo("  Expected facts:")
            for f_item in facts:
                click.echo(f"    • {f_item}")
            click.echo()

        # Show assertions
        assertions = expectations.get("assertions", [])
        if assertions:
            click.echo("  Assertions:")
            for j, a in enumerate(assertions, 1):
                click.echo(f"    {j}. {a}")
            click.echo()

        # Show tool limits
        trace = expectations.get("trace_expectations", {})
        limits = trace.get("tool_limits", {})
        if limits:
            limits_str = ", ".join(f"{k} ≤ {v}" for k, v in limits.items())
            click.echo(f"  Tool limits: {limits_str}")
            click.echo()

        # Collect decision
        choice = click.prompt(
            "  [A]pprove / [E]dit / [S]kip / [R]emove",
            type=click.Choice(["a", "e", "s", "r"], case_sensitive=False),
            default="a",
            show_choices=False,
        )

        if choice.lower() == "a":
            result.approved.append(tc_id)
            final_cases.append(tc)
            click.echo(click.style("  ✓ Approved", fg="green"))

        elif choice.lower() == "e":
            edited_tc = _edit_test_case(tc)
            result.modified[tc_id] = edited_tc
            final_cases.append(edited_tc)
            click.echo(click.style("  ✎ Modified", fg="yellow"))

        elif choice.lower() == "s":
            # Skip = keep as-is but don't explicitly approve
            result.approved.append(tc_id)
            final_cases.append(tc)
            click.echo(click.style("  → Skipped (kept as-is)", fg="blue"))

        elif choice.lower() == "r":
            result.rejected.append(tc_id)
            click.echo(click.style("  ✗ Removed", fg="red"))

        click.echo()

    # Summary
    click.echo(f"\n{'━' * 50}")
    click.echo(click.style("  Review Complete", bold=True))
    click.echo(f"{'━' * 50}")
    click.echo(f"  Approved: {len(result.approved)}")
    click.echo(f"  Modified: {len(result.modified)}")
    click.echo(f"  Removed:  {len(result.rejected)}")
    click.echo(f"  Final:    {len(final_cases)} test cases")
    click.echo()

    if not final_cases:
        click.echo("No test cases remaining. Nothing to write.")
        return result

    if click.confirm("  Write final ground_truth.yaml?", default=True):
        _write_final(eval_dir, data, final_cases)
        click.echo(click.style(f"\n  ✓ Written to {eval_dir / 'ground_truth.yaml'}", fg="green"))

        # Also promote generated_* instruction files if they exist
        _promote_generated_files(eval_dir)
    else:
        click.echo("  Aborted. Draft files remain in eval/ for manual editing.")

    return result


def _edit_test_case(tc: dict) -> dict:
    """Interactive editing of a single test case."""
    tc = dict(tc)  # shallow copy
    expectations = dict(tc.get("expectations", {}))
    tc["expectations"] = expectations

    click.echo()
    edit_what = click.prompt(
        "  What to edit? [P]rompt / [A]ssertions / [T]ool limits / [F]acts / [D]ifficulty",
        type=click.Choice(["p", "a", "t", "f", "d"], case_sensitive=False),
        show_choices=False,
    )

    if edit_what.lower() == "p":
        current = tc.get("inputs", {}).get("prompt", "")
        new_prompt = click.prompt("  New prompt", default=current)
        tc["inputs"] = dict(tc.get("inputs", {}))
        tc["inputs"]["prompt"] = new_prompt

    elif edit_what.lower() == "a":
        assertions = list(expectations.get("assertions", []))
        click.echo(f"  Current assertions ({len(assertions)}):")
        for i, a in enumerate(assertions):
            click.echo(f"    {i+1}. {a}")

        action = click.prompt(
            "  [A]dd / [R]emove / [E]dit by number",
            type=click.Choice(["a", "r", "e"], case_sensitive=False),
            show_choices=False,
        )

        if action.lower() == "a":
            new_assertion = click.prompt("  New assertion")
            assertions.append(new_assertion)
        elif action.lower() == "r" and assertions:
            idx = click.prompt("  Remove which number", type=int) - 1
            if 0 <= idx < len(assertions):
                assertions.pop(idx)
        elif action.lower() == "e" and assertions:
            idx = click.prompt("  Edit which number", type=int) - 1
            if 0 <= idx < len(assertions):
                assertions[idx] = click.prompt("  New text", default=assertions[idx])

        expectations["assertions"] = assertions

    elif edit_what.lower() == "t":
        trace = dict(expectations.get("trace_expectations", {}))
        limits = dict(trace.get("tool_limits", {}))
        click.echo(f"  Current limits: {limits}")
        tool = click.prompt("  Tool name (e.g., Bash)", default="Bash")
        limit = click.prompt(f"  Max calls for {tool}", type=int, default=limits.get(tool, 15))
        limits[tool] = limit
        trace["tool_limits"] = limits
        expectations["trace_expectations"] = trace

    elif edit_what.lower() == "f":
        facts = list(expectations.get("expected_facts", []))
        click.echo(f"  Current facts: {facts}")
        action = click.prompt(
            "  [A]dd / [R]emove",
            type=click.Choice(["a", "r"], case_sensitive=False),
            show_choices=False,
        )
        if action.lower() == "a":
            new_fact = click.prompt("  New fact")
            facts.append(new_fact)
        elif action.lower() == "r" and facts:
            idx = click.prompt("  Remove which number (1-based)", type=int) - 1
            if 0 <= idx < len(facts):
                facts.pop(idx)
        expectations["expected_facts"] = facts

    elif edit_what.lower() == "d":
        current = tc.get("metadata", {}).get("difficulty", "medium")
        new_diff = click.prompt(
            "  Difficulty",
            type=click.Choice(["easy", "medium", "hard"]),
            default=current,
        )
        tc["metadata"] = dict(tc.get("metadata", {}))
        tc["metadata"]["difficulty"] = new_diff

    return tc


def _write_final(eval_dir: Path, original_data: dict, final_cases: list[dict]) -> None:
    """Write the final ground_truth.yaml with reviewed test cases."""
    data = {
        "metadata": original_data.get("metadata", {}),
        "test_cases": final_cases,
    }

    gt_path = eval_dir / "ground_truth.yaml"
    gt_path.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False))

    # Clean up the generated draft if it exists
    draft_path = eval_dir / "generated_ground_truth.yaml"
    if draft_path.exists():
        draft_path.unlink()


def _promote_generated_files(eval_dir: Path) -> None:
    """Move generated_* instruction files to their final names."""
    for prefix in ("thinking_instructions", "output_instructions"):
        generated = eval_dir / f"generated_{prefix}.md"
        final = eval_dir / f"{prefix}.md"
        if generated.exists():
            # Only overwrite if the final file is the TODO template
            if final.exists():
                content = final.read_text()
                if "TODO" in content:
                    final.write_text(generated.read_text())
                    generated.unlink()
                    logger.info(f"Promoted generated_{prefix}.md → {prefix}.md")
                else:
                    logger.info(
                        f"Kept existing {prefix}.md (not a template). "
                        f"Generated version saved as generated_{prefix}.md"
                    )
            else:
                generated.rename(final)
                logger.info(f"Promoted generated_{prefix}.md → {prefix}.md")
