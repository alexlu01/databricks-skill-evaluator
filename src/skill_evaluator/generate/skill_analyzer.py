"""Deterministic SKILL.md parser — extracts testable behaviors without LLM calls.

Parses markdown structure, code blocks, tables, and conditional language to
produce a SkillAnalysis that the test_case_generator uses as input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SkillStep:
    """A numbered workflow step extracted from SKILL.md."""

    number: int
    title: str
    description: str
    code_blocks: list[str] = field(default_factory=list)


@dataclass
class SkillAnalysis:
    """Structured representation of testable behaviors in a skill."""

    name: str
    description: str
    steps: list[SkillStep] = field(default_factory=list)
    scripts: list[str] = field(default_factory=list)
    cli_flags: list[str] = field(default_factory=list)
    error_scenarios: list[str] = field(default_factory=list)
    edge_cases: list[str] = field(default_factory=list)
    mcp_tools: list[str] = field(default_factory=list)
    prerequisites: list[str] = field(default_factory=list)
    config_values: dict[str, str] = field(default_factory=dict)

    def to_prompt_context(self) -> str:
        """Format as context for LLM prompt."""
        lines = [
            f"Skill: {self.name}",
            f"Description: {self.description}",
        ]

        if self.steps:
            lines.append(f"\nWorkflow Steps ({len(self.steps)}):")
            for step in self.steps:
                lines.append(f"  {step.number}. {step.title}: {step.description[:120]}")

        if self.scripts:
            lines.append(f"\nScripts ({len(self.scripts)}):")
            for s in self.scripts:
                lines.append(f"  - {s}")

        if self.cli_flags:
            lines.append(f"\nCLI Flags: {', '.join(self.cli_flags)}")

        if self.error_scenarios:
            lines.append(f"\nError Scenarios ({len(self.error_scenarios)}):")
            for e in self.error_scenarios:
                lines.append(f"  - {e}")

        if self.edge_cases:
            lines.append(f"\nEdge Cases ({len(self.edge_cases)}):")
            for e in self.edge_cases:
                lines.append(f"  - {e}")

        if self.mcp_tools:
            lines.append(f"\nMCP Tools: {', '.join(self.mcp_tools)}")

        if self.prerequisites:
            lines.append(f"\nPrerequisites: {', '.join(self.prerequisites)}")

        if self.config_values:
            lines.append("\nConfig Values:")
            for k, v in self.config_values.items():
                lines.append(f"  {k}: {v}")

        return "\n".join(lines)


def analyze_skill(name: str, description: str, content: str) -> SkillAnalysis:
    """Parse SKILL.md content into a structured SkillAnalysis.

    Args:
        name: Skill name from frontmatter.
        description: Skill description from frontmatter.
        content: Full SKILL.md text (including frontmatter).
    """
    # Strip frontmatter for analysis
    body = _strip_frontmatter(content)

    return SkillAnalysis(
        name=name,
        description=description,
        steps=_extract_steps(body),
        scripts=_extract_scripts(body),
        cli_flags=_extract_cli_flags(body),
        error_scenarios=_extract_error_scenarios(body),
        edge_cases=_extract_edge_cases(body),
        mcp_tools=_extract_mcp_tools(content),
        prerequisites=_extract_prerequisites(body),
        config_values=_extract_config_values(body),
    )


def _strip_frontmatter(content: str) -> str:
    """Remove YAML frontmatter from markdown."""
    if content.startswith("---"):
        end = content.find("---", 3)
        if end != -1:
            return content[end + 3:].strip()
    return content


def _extract_steps(body: str) -> list[SkillStep]:
    """Extract numbered workflow steps from ### headings."""
    steps = []
    # Match ### 1. Title or ### Step 1: Title patterns
    pattern = re.compile(
        r"^###\s+(?:Step\s+)?(\d+)[.:]\s*(.+?)$",
        re.MULTILINE,
    )

    matches = list(pattern.finditer(body))
    for i, match in enumerate(matches):
        number = int(match.group(1))
        title = match.group(2).strip()

        # Get content between this heading and the next
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        section = body[start:end].strip()

        # Extract code blocks from this section
        code_blocks = re.findall(r"```\w*\n(.*?)```", section, re.DOTALL)

        # Use first paragraph as description
        paragraphs = [p.strip() for p in section.split("\n\n") if p.strip() and not p.strip().startswith("```")]
        desc = paragraphs[0] if paragraphs else ""

        steps.append(SkillStep(
            number=number,
            title=title,
            description=desc[:300],
            code_blocks=code_blocks,
        ))

    return steps


def _extract_scripts(body: str) -> list[str]:
    """Extract script paths (python3 /path/to/script.py patterns)."""
    scripts = set()
    # Match python3 paths in code blocks and inline
    for match in re.finditer(r"python3\s+([\w/.~\-]+\.py)", body):
        scripts.add(match.group(1))
    # Also match standalone script paths
    for match in re.finditer(r"((?:~/|/|\./)[\w/.~\-]+\.(?:py|sh|bash))", body):
        scripts.add(match.group(1))
    return sorted(scripts)


def _extract_cli_flags(body: str) -> list[str]:
    """Extract CLI flags (--flag patterns)."""
    flags = set()
    for match in re.finditer(r"(--[\w][\w-]*)", body):
        flag = match.group(1)
        # Skip common markdown artifacts
        if flag not in ("--", "---"):
            flags.add(flag)
    return sorted(flags)


def _extract_error_scenarios(body: str) -> list[str]:
    """Extract error scenarios from tables and error handling sections."""
    scenarios = []

    # Extract from markdown tables (| Error | Fix | pattern)
    table_rows = re.findall(
        r"^\|\s*`?([^|`]+?)`?\s*\|\s*([^|]+?)\s*\|",
        body,
        re.MULTILINE,
    )
    for error, fix in table_rows:
        error = error.strip()
        fix = fix.strip()
        # Skip header rows
        if error.startswith("-") or error.lower() in ("error", "issue", "problem"):
            continue
        if error:
            scenarios.append(f"{error} → {fix}")

    # Extract from "If ... fails" or "If ... error" paragraphs
    for match in re.finditer(
        r"[Ii]f\s+(.{10,80}?)(?:fails?|error|cannot|unable)",
        body,
    ):
        scenarios.append(match.group(0).strip())

    return scenarios


def _extract_edge_cases(body: str) -> list[str]:
    """Extract edge cases from conditional language."""
    cases = []

    # "If output is X" / "If ... is empty" / "skip to step"
    for match in re.finditer(
        r"[Ii]f\s+(?:the\s+)?(?:output|result|response)\s+is\s+(.{5,80}?)(?:[,.]|\n)",
        body,
    ):
        cases.append(match.group(0).strip().rstrip(",."))

    # Sentinel values in backticks
    for match in re.finditer(
        r"`(NO_\w+|EMPTY|NONE|NOT_FOUND)`",
        body,
    ):
        cases.append(f"Sentinel value: {match.group(1)}")

    # "only the current" / "single" vs "all" patterns
    if re.search(r"--all\b", body) and re.search(r"--session\b", body):
        cases.append("Single item vs batch operation (--session vs --all)")

    return cases


def _extract_mcp_tools(content: str) -> list[str]:
    """Extract MCP tool references."""
    tools = set()
    for match in re.finditer(r"mcp__(\w+)__(\w+)", content):
        tools.add(f"mcp__{match.group(1)}__{match.group(2)}")
    return sorted(tools)


def _extract_prerequisites(body: str) -> list[str]:
    """Extract prerequisites from the Prerequisites section."""
    prereqs = []

    # Find prerequisites section
    prereq_match = re.search(
        r"##\s*Prerequisites?\s*\n(.*?)(?=\n##|\Z)",
        body,
        re.DOTALL | re.IGNORECASE,
    )
    if prereq_match:
        section = prereq_match.group(1)
        # Extract bullet items
        for match in re.finditer(r"^[-*]\s+(.+)$", section, re.MULTILINE):
            prereqs.append(match.group(1).strip())

    return prereqs


def _extract_config_values(body: str) -> dict[str, str]:
    """Extract hardcoded config values (key: value in Config sections or bold key patterns)."""
    config: dict[str, str] = {}

    # Find Config section
    config_match = re.search(
        r"##\s*Config\w*\s*\n(.*?)(?=\n##|\Z)",
        body,
        re.DOTALL | re.IGNORECASE,
    )
    if config_match:
        section = config_match.group(1)
        # **Key:** `value` or **Key:** value
        for match in re.finditer(
            r"\*\*(\w[\w\s]*?)\*\*[:\s]+`?([^`\n]+)`?",
            section,
        ):
            key = match.group(1).strip().lower().replace(" ", "_")
            val = match.group(2).strip()
            config[key] = val

    # Also extract --project, --branch patterns with their values
    for match in re.finditer(r"--(project|branch|profile)\s+(\S+)", body):
        config[match.group(1)] = match.group(2)

    return config
