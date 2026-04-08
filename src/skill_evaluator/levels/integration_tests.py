"""Level 2: Integration Tests (#405) — User-provided pytest integration tests.

Discovers and runs user-provided pytest files marked with @pytest.mark.integration
from eval/tests/. Injects Databricks workspace credentials as environment variables.
Also performs built-in connectivity checks (workspace reachable, MCP tools resolvable).

Falls back to legacy agent-based execution when no user integration tests exist
but ground_truth.yaml has test cases.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from .base import EvalLevel, LevelConfig, LevelResult

logger = logging.getLogger(__name__)


class IntegrationTestLevel(EvalLevel):
    """Run user-provided integration tests against real Databricks workspace."""

    @property
    def name(self) -> str:
        return "integration"

    @property
    def level_number(self) -> int:
        return 2

    @property
    def requires_workspace(self) -> bool:
        return True

    def run(self, config: LevelConfig) -> LevelResult:
        feedbacks: list[dict[str, Any]] = []

        # Phase 1: Built-in connectivity checks
        logger.info("Running connectivity checks...")
        connectivity_feedbacks = self._check_connectivity(config)
        feedbacks.extend(connectivity_feedbacks)

        # Phase 2: Run user-provided integration tests
        from .pytest_runner import resolve_test_dir, run_pytest_with_markers
        test_dir = resolve_test_dir(config.skill.path, config.test_instructions)
        user_test_feedbacks: list[dict[str, Any]] = []
        if test_dir:
            logger.info(f"Discovering integration tests in {test_dir}...")
            env_vars = self._build_test_env(config)
            user_test_feedbacks = run_pytest_with_markers(
                test_dir=test_dir,
                marker="integration",
                timeout=300,
                env_vars=env_vars,
                feedback_prefix="integration/pytest",
            )
            feedbacks.extend(user_test_feedbacks)

        # Phase 3: Legacy fallback — if no user integration tests found AND
        # ground_truth.yaml has test cases, fall back to agent-based execution
        has_user_tests = len(user_test_feedbacks) > 0
        if not has_user_tests and config.test_instructions.has_ground_truth:
            logger.info("No user integration tests found, falling back to agent execution...")
            legacy_feedbacks, task_results, trace_ids = self._run_legacy_agent_tests(config)
            feedbacks.extend(legacy_feedbacks)
        else:
            task_results = None
            trace_ids = []

        # Score
        scorable = [f for f in feedbacks if f["value"] in ("pass", "fail")]
        total = len(scorable)
        passed = sum(1 for f in scorable if f["value"] == "pass")
        score = passed / total if total > 0 else 1.0

        return LevelResult(
            level=self.name,
            score=score,
            feedbacks=feedbacks,
            task_results=task_results,
            metadata={
                "user_integration_tests": len(user_test_feedbacks),
                "connectivity_checks": sum(
                    1 for f in feedbacks if "connectivity" in f.get("name", "")
                ),
                "used_legacy_agent": not has_user_tests and config.test_instructions.has_ground_truth,
            },
            trace_ids=trace_ids,
        )

    def _check_connectivity(self, config: LevelConfig) -> list[dict[str, Any]]:
        """Verify workspace and MCP server connectivity."""
        feedbacks = []

        # Check workspace is configured
        if config.workspace and config.workspace.host:
            feedbacks.append({
                "name": "integration/connectivity/workspace",
                "value": "pass",
                "rationale": f"Workspace configured: {config.workspace.host}",
                "source": "CODE",
            })
        else:
            feedbacks.append({
                "name": "integration/connectivity/workspace",
                "value": "fail",
                "rationale": "No Databricks workspace configured. Run 'dse auth' first.",
                "source": "CODE",
            })

        # Check MCP tools resolvable
        if config.mcp_config and config.mcp_config.servers:
            if not config.mcp_config.available_tools:
                config.mcp_config.resolve_available_tools()

            for server_name in config.mcp_config.servers:
                prefix = f"mcp__{server_name}__"
                server_tools = [
                    t for t in config.mcp_config.available_tools
                    if t.startswith(prefix)
                ]
                if server_tools:
                    feedbacks.append({
                        "name": f"integration/connectivity/mcp/{server_name}",
                        "value": "pass",
                        "rationale": f"MCP server '{server_name}' resolved {len(server_tools)} tools",
                        "source": "CODE",
                    })
                else:
                    feedbacks.append({
                        "name": f"integration/connectivity/mcp/{server_name}",
                        "value": "fail",
                        "rationale": f"MCP server '{server_name}' has no resolvable tools",
                        "source": "CODE",
                    })

        return feedbacks

    def _build_test_env(self, config: LevelConfig) -> dict[str, str]:
        """Build environment variables for user integration tests."""
        env: dict[str, str] = {}
        if config.workspace:
            if config.workspace.host:
                env["DATABRICKS_HOST"] = config.workspace.host
            if config.workspace.profile:
                env["DATABRICKS_PROFILE"] = config.workspace.profile
            if config.workspace.catalog:
                env["TEST_CATALOG"] = config.workspace.catalog
            if config.workspace.schema:
                env["TEST_SCHEMA"] = config.workspace.schema
            if config.workspace.warehouse_id:
                env["WAREHOUSE_ID"] = config.workspace.warehouse_id
        return env

    def _run_legacy_agent_tests(
        self, config: LevelConfig
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        """Legacy fallback: run agent against ground_truth.yaml test cases.

        Returns (feedbacks, task_results, trace_ids).
        """
        from ..agent.executor import run_agent_sync_wrapper

        feedbacks: list[dict[str, Any]] = []
        task_results: list[dict[str, Any]] = []
        trace_ids: list[str] = []

        integration_cases = config.test_instructions.get_test_cases_by_category("integration")
        if not integration_cases:
            integration_cases = config.test_instructions.ground_truth

        if not integration_cases:
            feedbacks.append({
                "name": "integration/legacy/no_test_cases",
                "value": "skip",
                "rationale": "No test cases available for integration testing",
                "source": "CODE",
            })
            return feedbacks, task_results, trace_ids

        all_scores = []
        for case in integration_cases:
            prompt = case.inputs.get("prompt", "")
            case_id = case.id
            logger.info(f"Legacy integration test: {case_id}")

            if not prompt or not prompt.strip():
                feedbacks.append({
                    "name": f"integration/legacy/{case_id}/execution",
                    "value": "skip",
                    "rationale": "Test case has empty or missing prompt",
                    "source": "CODE",
                })
                continue

            start_time = time.time()
            try:
                result = run_agent_sync_wrapper(
                    prompt=prompt,
                    skill_md=config.skill.skill_md_content,
                    mcp_config=config.mcp_config.servers if config.mcp_config else None,
                    timeout_seconds=config.agent_timeout,
                    model=config.agent_model,
                    mlflow_experiment=config.workspace.experiment_path,
                    skill_name=config.skill.name,
                )
                execution_time = time.time() - start_time

                success = result.response_text and len(result.response_text) > 10
                feedbacks.append({
                    "name": f"integration/legacy/{case_id}/execution",
                    "value": "pass" if success else "fail",
                    "rationale": f"Agent completed in {execution_time:.1f}s"
                    if success else "Agent returned empty or very short response",
                    "source": "CODE",
                })

                # Check trace-based expectations
                trace_feedbacks = self._check_trace_expectations(case, result)
                feedbacks.extend(trace_feedbacks)

                # Check tool call success rate
                if result.trace_metrics:
                    total_calls = result.trace_metrics.total_tool_calls
                    failed_calls = sum(
                        1 for tc in result.trace_metrics.tool_calls
                        if tc.success is False
                    )
                    success_rate = (total_calls - failed_calls) / total_calls if total_calls > 0 else 1.0
                    feedbacks.append({
                        "name": f"integration/legacy/{case_id}/tool_success_rate",
                        "value": "pass" if success_rate >= 0.8 else "fail",
                        "rationale": f"Tool success rate: {success_rate:.0%} ({total_calls - failed_calls}/{total_calls})",
                        "source": "CODE",
                    })

                task_score = 1.0 if success else 0.0
                all_scores.append(task_score)

                if result.mlflow_trace_id:
                    trace_ids.append(result.mlflow_trace_id)

                task_results.append({
                    "task_id": case_id,
                    "execution_time_s": execution_time,
                    "success": success,
                    "tool_calls": result.trace_metrics.total_tool_calls if result.trace_metrics else 0,
                    "mlflow_trace_id": result.mlflow_trace_id,
                })

            except Exception as e:
                execution_time = time.time() - start_time
                logger.error(f"Legacy integration test failed for {case_id}: {e}")
                feedbacks.append({
                    "name": f"integration/legacy/{case_id}/execution",
                    "value": "fail",
                    "rationale": f"Agent execution failed after {execution_time:.1f}s: {e}",
                    "source": "CODE",
                })
                all_scores.append(0.0)

        return feedbacks, task_results, trace_ids

    def _check_trace_expectations(self, case, result) -> list[dict[str, Any]]:
        """Check trace-based expectations from ground_truth."""
        from .shared_validators import check_trace_expectations

        trace = result.trace_metrics
        if not trace:
            return []

        return check_trace_expectations(
            case_id=case.id,
            trace=trace,
            expectations=case.expectations or {},
            level_prefix="integration/legacy",
        )
