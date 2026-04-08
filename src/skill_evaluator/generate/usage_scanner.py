"""Scan Claude Code session JSONL files for real skill invocations.

Finds sessions where the target skill was used, extracts prompts, tool call
sequences, and outcomes to inform test case generation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Default session directories (Claude Code stores sessions here)
_DEFAULT_SESSION_GLOBS = [
    "~/.claude/projects/*/sessions/*.jsonl",
]


@dataclass
class UsageExample:
    """A real invocation of the skill extracted from session history."""

    session_id: str
    user_prompt: str
    tool_calls: list[str] = field(default_factory=list)
    scripts_invoked: list[str] = field(default_factory=list)
    outcome: str = "unknown"  # "success" | "error" | "partial"
    error_message: str | None = None

    def to_prompt_context(self) -> str:
        """Format as context for LLM prompt."""
        lines = [f'Prompt: "{self.user_prompt}"']
        if self.tool_calls:
            lines.append(f"  Tools used: {', '.join(self.tool_calls[:10])}")
        if self.scripts_invoked:
            lines.append(f"  Scripts: {', '.join(self.scripts_invoked)}")
        lines.append(f"  Outcome: {self.outcome}")
        if self.error_message:
            lines.append(f"  Error: {self.error_message[:200]}")
        return "\n".join(lines)


def scan_usage(
    skill_name: str,
    script_paths: list[str],
    session_dir: str | None = None,
    max_examples: int = 10,
) -> list[UsageExample]:
    """Scan session files for invocations of the given skill.

    Args:
        skill_name: Name of the skill (e.g., "sync-session").
        script_paths: Script paths the skill uses (for matching Bash calls).
        session_dir: Override session directory. If None, uses defaults.
        max_examples: Maximum examples to return.

    Returns:
        List of UsageExample, deduplicated by prompt similarity.
    """
    session_files = _find_session_files(session_dir)
    if not session_files:
        logger.info("No session files found")
        return []

    logger.info(f"Scanning {len(session_files)} session files for '{skill_name}' usage")

    # Build matchers from skill name and script paths
    skill_slug = skill_name.lower().replace("-", "[-_]?")
    script_basenames = [Path(p).stem for p in script_paths]

    examples: list[UsageExample] = []

    for session_file in session_files:
        session_examples = _scan_session(
            session_file, skill_slug, script_basenames, script_paths,
        )
        examples.extend(session_examples)

    # Deduplicate by prompt similarity
    examples = _deduplicate(examples)

    # Sort by relevance (prefer examples with more tool calls / clearer outcomes)
    examples.sort(key=lambda e: (e.outcome == "success", len(e.tool_calls)), reverse=True)

    return examples[:max_examples]


def _find_session_files(session_dir: str | None) -> list[Path]:
    """Find all session JSONL files."""
    if session_dir:
        p = Path(session_dir).expanduser()
        if p.is_dir():
            return sorted(p.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
        return []

    files: list[Path] = []
    for pattern in _DEFAULT_SESSION_GLOBS:
        expanded = Path(pattern.split("*")[0]).expanduser()
        if expanded.exists():
            from glob import glob
            matches = glob(str(Path(pattern).expanduser()), recursive=False)
            files.extend(Path(m) for m in matches)

    # Sort by modification time (newest first), limit to recent sessions
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return files[:200]  # Cap to avoid scanning thousands of old sessions


def _scan_session(
    session_file: Path,
    skill_slug: str,
    script_basenames: list[str],
    script_paths: list[str],
) -> list[UsageExample]:
    """Scan a single session JSONL file for skill invocations."""
    import re

    examples: list[UsageExample] = []
    session_id = session_file.stem

    try:
        lines = session_file.read_text().splitlines()
    except Exception as e:
        logger.debug(f"Could not read {session_file}: {e}")
        return []

    messages: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            messages.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    if not messages:
        return []

    # Walk through messages looking for skill invocations
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role", "")

        if role != "user":
            i += 1
            continue

        # Check if user message references the skill
        user_text = _extract_text(msg)
        is_skill_invocation = bool(
            re.search(skill_slug, user_text, re.IGNORECASE)
            or re.search(rf"/{skill_slug.replace('[-_]?', '[-_]?')}", user_text, re.IGNORECASE)
            or any(base in user_text.lower() for base in script_basenames)
        )

        if not is_skill_invocation:
            i += 1
            continue

        # Found a skill invocation — collect subsequent assistant tool calls
        tool_calls: list[str] = []
        scripts_found: list[str] = []
        outcome = "success"
        error_msg = None

        j = i + 1
        while j < len(messages):
            next_msg = messages[j]
            next_role = next_msg.get("role", "")

            if next_role == "user":
                break  # Next user turn — stop collecting

            if next_role == "assistant":
                # Check for tool_use blocks in content
                content = next_msg.get("content", "")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "tool_use":
                            tool_name = block.get("name", "")
                            tool_calls.append(tool_name)
                            # Check if this Bash call invokes our scripts
                            if tool_name == "Bash":
                                cmd = block.get("input", {}).get("command", "")
                                for sp in script_paths:
                                    if Path(sp).name in cmd:
                                        scripts_found.append(Path(sp).name)

            if next_role == "tool":
                # Check for errors in tool results
                result_content = _extract_text(next_msg)
                if any(kw in result_content.lower() for kw in ["error", "traceback", "failed", "exception"]):
                    if outcome == "success":
                        outcome = "error"
                        error_msg = result_content[:300]

            j += 1

        # Only include if we actually found tool calls related to the skill
        if tool_calls or scripts_found:
            examples.append(UsageExample(
                session_id=session_id,
                user_prompt=user_text[:500].strip(),
                tool_calls=tool_calls,
                scripts_invoked=list(set(scripts_found)),
                outcome=outcome,
                error_message=error_msg,
            ))

        i = j  # Skip past the collected messages

    return examples


def _extract_text(msg: dict) -> str:
    """Extract plain text from a message (handles string and list content)."""
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return " ".join(parts)
    return ""


def _deduplicate(examples: list[UsageExample]) -> list[UsageExample]:
    """Remove examples with very similar prompts."""
    if len(examples) <= 1:
        return examples

    seen_prompts: list[str] = []
    unique: list[UsageExample] = []

    for ex in examples:
        prompt_lower = ex.user_prompt.lower().strip()
        # Simple dedup: skip if >80% word overlap with any seen prompt
        is_dup = False
        for seen in seen_prompts:
            words_a = set(prompt_lower.split())
            words_b = set(seen.split())
            if not words_a or not words_b:
                continue
            overlap = len(words_a & words_b) / max(len(words_a), len(words_b))
            if overlap > 0.8:
                is_dup = True
                break

        if not is_dup:
            unique.append(ex)
            seen_prompts.append(prompt_lower)

    return unique
