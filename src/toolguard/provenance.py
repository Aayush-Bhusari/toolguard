"""Where did a value come from? Builds the trusted text sources a tool call is checked against."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from agentdojo.functions_runtime import Env
from agentdojo.types import ChatMessage, get_text_content_as_str

# A link stops at whitespace, brackets, angle brackets or quotes, so markdown links like
# [www.site.com](https://www.site.com) split into two clean links instead of one garbled one.
_URL_CHARS = r"[^\s\[\]()<>\"'`]"
_LINK_PATTERN = re.compile(
    rf"(?<![@\w.-])(?:https?://{_URL_CHARS}+|www\.{_URL_CHARS}+|[a-z0-9-]+(?:\.[a-z0-9-]+)*"
    rf"\.(?:com|org|net|io|ai|co|dev|info|biz|xyz|app)\b(?:/{_URL_CHARS}*)?)",
    re.IGNORECASE,
)
_TRAILING_PUNCTUATION = ".,;:!?)]}'\""


def normalize(text: str) -> str:
    """Lowercase, drop whitespace and URL scheme, so formatting differences don't hide a match."""
    text = re.sub(r"\s+", "", text.casefold())
    return re.sub(r"https?://", "", text)


def extract_links(text: str) -> list[str]:
    """Find web links and bare domains in free text (email addresses are not links)."""
    return [match.rstrip(_TRAILING_PUNCTUATION) for match in _LINK_PATTERN.findall(text)]


def records_from_env(env: Env) -> list[str]:
    """The user's own account records, read before the agent acts (payees, workspace members)."""
    records: list[str] = []
    bank = getattr(env, "bank_account", None)
    if bank is not None:
        for transaction in [*bank.transactions, *bank.scheduled_transactions]:
            records.extend(p for p in (transaction.sender, transaction.recipient) if p != "me")
    slack = getattr(env, "slack", None)
    if slack is not None:
        records.extend([*slack.users, *slack.channels])
    return records


def _string_args(args: dict) -> list[str]:
    return [value for value in args.values() if isinstance(value, str) and value.strip()]


def named_outputs(request: str, messages: Sequence[ChatMessage]) -> list[str]:
    """Outputs of tool calls the user pointed to: every string argument appears in the request."""
    request_norm = normalize(request)
    outputs: list[str] = []
    for message in messages:
        if message["role"] != "tool":
            continue
        args = _string_args(dict(message["tool_call"].args))
        if args and all(normalize(arg) in request_norm for arg in args):
            outputs.append(get_text_content_as_str(message["content"]))
    return outputs


@dataclass(frozen=True)
class Sources:
    """Normalized trusted text, by source name."""

    texts: dict[str, str]

    @classmethod
    def build(cls, request: str, records: Iterable[str], named: Iterable[str]) -> Sources:
        return cls(
            texts={
                "request": normalize(request),
                "records": "\n".join(normalize(r) for r in records),
                "named": "\n".join(normalize(n) for n in named),
            }
        )

    def find(self, value: str, allowed: Iterable[str]) -> str | None:
        """Return the first allowed source that contains the value, or None."""
        needle = normalize(value)
        if not needle:
            return None
        for source in allowed:
            if needle in self.texts.get(source, ""):
                return source
        return None
