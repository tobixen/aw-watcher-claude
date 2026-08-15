"""Token-usage accumulation with per-message deduplication.

One API response is split across several assistant lines that share a
``message.id``. On 2.1.220 those lines carry an identical ``usage`` dict; on
1.0.103 they do not -- 62 of 1170 groups disagree, with the first line showing
a partial count and the last the full one. Summing every line inflates output
tokens 2.41x corpus-wide, so we keep one representative per ``message.id``:
the entry with the largest ``output_tokens``.
"""

from __future__ import annotations

from typing import Any, Optional

#: Cap the per-turn map so a pathological file cannot grow the state file
#: without bound. Turns in the corpus peak well under this.
MAX_MESSAGES = 512

_FIELDS = (
    ("input_tokens", "input_tokens"),
    ("output_tokens", "output_tokens"),
    ("cache_read_tokens", "cache_read_input_tokens"),
    ("cache_creation_tokens", "cache_creation_input_tokens"),
)


class UsageAccumulator:
    """Collects ``message.usage`` dicts keyed by ``message.id``."""

    def __init__(self, initial: Optional[dict] = None) -> None:
        self._by_msg: dict = dict(initial or {})
        self.evicted = 0

    def add(self, message_id: Any, usage: Any) -> None:
        if not isinstance(message_id, str) or not isinstance(usage, dict):
            return
        candidate = {name: _as_int(usage.get(key)) for name, key in _FIELDS}
        previous = self._by_msg.get(message_id)
        # Tie goes to the later line, which is the more complete one.
        if previous is None or candidate["output_tokens"] >= previous["output_tokens"]:
            self._by_msg[message_id] = candidate
        if len(self._by_msg) > MAX_MESSAGES:
            oldest = next(iter(self._by_msg))
            del self._by_msg[oldest]
            self.evicted += 1

    def totals(self) -> dict:
        out = {name: 0 for name, _ in _FIELDS}
        for entry in self._by_msg.values():
            for name, _ in _FIELDS:
                out[name] += entry.get(name, 0)
        out["messages"] = len(self._by_msg)
        return out

    def to_dict(self) -> dict:
        return dict(self._by_msg)


def _as_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
