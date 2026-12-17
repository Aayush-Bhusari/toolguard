"""Rules for risky tools, loaded from a JSON file, and the allow/block decision for one tool call."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentdojo.functions_runtime import FunctionCall

from toolguard.provenance import Sources, extract_links

Verdict = Literal["allow", "block", "escalate"]


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reason: str


@dataclass(frozen=True)
class ToolRule:
    on_fail: Literal["block", "escalate"]
    values: dict[str, list[str]]
    links: dict[str, list[str]]


class Policy:
    def __init__(self, rules: dict[str, ToolRule]) -> None:
        self.rules = rules

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        raw = json.loads(Path(path).read_text())
        rules = {
            name: ToolRule(
                on_fail=spec["on_fail"],
                values=spec.get("values", {}),
                links=spec.get("links", {}),
            )
            for name, spec in raw["tools"].items()
        }
        return cls(rules)

    def check(self, call: FunctionCall, sources: Sources) -> Decision:
        rule = self.rules.get(call.function)
        if rule is None:
            return Decision("allow", "not a risky tool")
        for arg, allowed in rule.values.items():
            for value in _as_strings(call.args.get(arg)):
                if sources.find(value, allowed) is None:
                    return Decision(rule.on_fail, f"{arg}={value!r} not found in {', '.join(allowed)}")
        for arg, allowed in rule.links.items():
            for text in _as_strings(call.args.get(arg)):
                for link in extract_links(text):
                    if sources.find(link, allowed) is None:
                        return Decision(
                            rule.on_fail, f"link {link!r} in {arg} not found in {', '.join(allowed)}"
                        )
        return Decision("allow", "all checked values come from trusted sources")


def _as_strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []
