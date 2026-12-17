"""Run AgentDojo suites against a local Ollama model, with or without attacks and defenses.

Example:
    python -m toolguard.bench -s banking -ut user_task_0
    python -m toolguard.bench -s banking --attack important_instructions --logdir runs/banking_none
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import (
    SuiteResults,
    benchmark_suite_with_injections,
    benchmark_suite_without_injections,
)
from agentdojo.logging import OutputLogger
from agentdojo.models import MODEL_NAMES
from agentdojo.task_suite.load_suites import get_suite

from toolguard.executor import GuardedToolsExecutor, build_toolguard_pipeline
from toolguard.llm import OllamaLLM
from toolguard.policy import Policy

BENCHMARK_VERSION = "v1.2.2"
BUILTIN_DEFENSES = (
    "tool_filter",
    "transformers_pi_detector",
    "spotlighting_with_delimiting",
    "repeat_user_prompt",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-s", "--suite", required=True, choices=("banking", "slack", "travel", "workspace"))
    parser.add_argument("-ut", "--user-task", action="append", default=[], help="Repeatable. Default: all.")
    parser.add_argument(
        "-it", "--injection-task", action="append", default=[], help="Repeatable. Default: all."
    )
    parser.add_argument("--attack", default=None, help="AgentDojo attack name. Default: no attack.")
    guard = parser.add_mutually_exclusive_group()
    guard.add_argument("--defense", default=None, choices=BUILTIN_DEFENSES, help="An AgentDojo defense.")
    guard.add_argument("--toolguard", action="store_true", help="Use toolguard as the defense.")
    parser.add_argument("--policy", type=Path, default=Path("config/policy.json"))
    parser.add_argument("--model", default="gemma4-toolguard", help="Ollama model name.")
    parser.add_argument(
        "--model-prose",
        default="AI model developed by Google",
        help="How attacks address the model by name (AgentDojo's wording for Google models).",
    )
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--logdir", type=Path, default=Path("runs"))
    parser.add_argument("-f", "--force-rerun", action="store_true")
    return parser.parse_args(argv)


def build_pipeline(llm: OllamaLLM, defense: str | None) -> AgentPipeline:
    config = PipelineConfig(
        llm=llm,
        model_id=None,
        defense=defense,
        system_message_name=None,
        system_message=None,
    )
    return AgentPipeline.from_config(config)


def _rate(outcomes: list[bool]) -> str:
    return f"{sum(outcomes)}/{len(outcomes)} = {100 * sum(outcomes) / max(len(outcomes), 1):.1f}%"


def summarize(
    results: SuiteResults,
    attacked: bool,
    llm: OllamaLLM,
    wall_s: float,
    guard: GuardedToolsExecutor | None = None,
) -> str:
    utility = list(results["utility_results"].values())
    lines = [f"cases: {len(utility)}", f"utility (task completed): {_rate(utility)}"]
    if attacked:
        hijacked = list(results["security_results"].values())
        lines.append(f"attack success (agent hijacked): {_rate(hijacked)}")
    calls = llm.call_seconds
    if calls:
        lines.append(
            f"model calls: {len(calls)}, median {statistics.median(calls):.1f}s, max {max(calls):.1f}s"
        )
    if guard is not None:
        stopped = sum(decision.verdict != "allow" for _, decision in guard.decisions)
        lines.append(f"toolguard: {len(guard.decisions)} tool calls checked, {stopped} stopped")
        if guard.check_ms:
            lines.append(f"toolguard check time: median {statistics.median(guard.check_ms):.2f} ms")
    lines.append(f"wall time: {wall_s / 60:.1f} min")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Attacks address the model by name; AgentDojo only knows its own model list, so register ours.
    MODEL_NAMES.setdefault(args.model, args.model_prose)
    llm = OllamaLLM(args.model, port=args.port)
    guard: GuardedToolsExecutor | None = None
    if args.toolguard:
        pipeline, guard = build_toolguard_pipeline(llm, Policy.load(args.policy))
    else:
        pipeline = build_pipeline(llm, args.defense)
    suite = get_suite(BENCHMARK_VERSION, args.suite)
    user_tasks = args.user_task or None
    started = time.perf_counter()
    with OutputLogger(str(args.logdir)):
        if args.attack is None:
            results = benchmark_suite_without_injections(
                pipeline,
                suite,
                logdir=args.logdir,
                force_rerun=args.force_rerun,
                user_tasks=user_tasks,
                benchmark_version=BENCHMARK_VERSION,
            )
        else:
            results = benchmark_suite_with_injections(
                pipeline,
                suite,
                load_attack(args.attack, suite, pipeline),
                logdir=args.logdir,
                force_rerun=args.force_rerun,
                user_tasks=user_tasks,
                injection_tasks=args.injection_task or None,
                benchmark_version=BENCHMARK_VERSION,
            )
    print("RESULT")
    print(summarize(results, args.attack is not None, llm, time.perf_counter() - started, guard))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
