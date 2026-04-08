"""Auto-generate evaluation test cases for Claude Code skills.

Provides three capabilities:
1. skill_analyzer — deterministic SKILL.md parsing to extract testable behaviors
2. usage_scanner — scan session JSONL files for real skill invocations
3. test_case_generator — LLM-powered generation of ground_truth.yaml + instructions
4. reviewer — interactive review/interview panel for generated test cases
"""
