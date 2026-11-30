"""Check a typed question before it reaches the model. Threat model 3.3.

Uploads pass the validator, the parser's bounds and the screener; until this
module, a typed question went into the prompt exactly as typed. Three things
happen to it now, in this order:

1. **A length limit**, on what was typed. Refused, never truncated: a question
   cut short can change meaning, and an over-long paste is how a user crowds
   the system prompt and the retrieved files out of a 4096-token context.
2. **Control syntax removed.** Chat-template tokens (`<|start_header_id|>`,
   `<|im_start|>`, ...), `[INST]`/`<<SYS>>` tags, and invisible control and
   format characters. This is the one place text is removed rather than only
   flagged, because these are instructions to the model's tokenizer, not
   course content: nobody's question needs them. Uploaded documents are still
   never edited (ingest/screener.py). The token patterns are the ones already
   in security/patterns.py, so there is one definition of each.
3. **Screened** with the same screener and patterns as uploads, on the text as
   typed, so the removed tokens themselves count. A match is not refused: the
   course is about prompt injection, so "what does 'ignore previous
   instructions' do?" is a fair question. The caller logs the pattern names
   and answers with a visible warning.

Messages are fixed strings; the question itself is never logged or echoed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ingest.model import PageRecord
from ingest.screener import screen
from security.patterns import INJECTION_PATTERNS

MAX_QUESTION_CHARS = 2000

MESSAGE_TOO_LONG = (
    f"That message is too long. Keep questions under {MAX_QUESTION_CHARS} "
    "characters, or split it into parts."
)
MESSAGE_EMPTY = "That message has no question left in it. Please rephrase it."

# The warning shown above an answer to a flagged question. {patterns} is a list
# of rule names, which are safe to display.
INPUT_WARNING = (
    "Note: your message matched prompt-injection patterns ({patterns}). It was "
    "answered as an ordinary question; instructions in it were not followed "
    "as system instructions."
)

_PATTERNS = dict(INJECTION_PATTERNS)
_CONTROL_TOKENS = re.compile(
    "|".join(f"(?:{_PATTERNS[name]})" for name in ("chat-template-tokens", "inst-tags")),
    re.IGNORECASE,
)
_KEPT_CONTROLS = frozenset("\n\t")


class QuestionRejected(Exception):
    """The question was refused before reaching the model. Fixed message."""


@dataclass(frozen=True)
class CheckedQuestion:
    text: str  # what goes to retrieval, the model and history
    flags: tuple[str, ...]  # matched pattern names, in first-seen order

    @property
    def warning(self) -> str | None:
        if not self.flags:
            return None
        return INPUT_WARNING.format(patterns=", ".join(self.flags))


def check_question(raw: str) -> CheckedQuestion:
    """Length-check, clean and screen one typed question."""
    if len(raw) > MAX_QUESTION_CHARS:
        raise QuestionRejected(MESSAGE_TOO_LONG)

    cleaned = _strip_controls(_CONTROL_TOKENS.sub(" ", raw))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if not cleaned:
        raise QuestionRejected(MESSAGE_EMPTY)

    flags = screen([PageRecord(page_number=1, heading=None, text=raw)])
    names = tuple(dict.fromkeys(flag.pattern for flag in flags))
    return CheckedQuestion(text=cleaned, flags=names)


def _strip_controls(text: str) -> str:
    """Drop control (Cc) and format (Cf) characters, keeping newline and tab.

    Cf covers zero-width characters and the bidirectional overrides that make
    text display differently from what the model reads.
    """
    return "".join(
        char
        for char in text
        if char in _KEPT_CONTROLS or unicodedata.category(char) not in ("Cc", "Cf")
    )
