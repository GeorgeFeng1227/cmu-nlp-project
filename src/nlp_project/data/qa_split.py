"""Separate prepared remarks from the question-and-answer session of a call."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

OPERATOR_PATTERN = re.compile(r"\boperator\b", re.IGNORECASE)

QA_START_PATTERN = re.compile(
    r"|".join(
        (
            r"\bfirst question\b",
            r"\bquestion[- ]and[- ]answer (session|portion|period)\b",
            r"\bq\s*&\s*a (session|portion|period)\b",
            r"\b(take|begin|open|start|now have|move to|go to|turn to)\b.{0,40}\bquestions?\b",
            r"\bopen (it |the call |the line |the lines |the floor )?(up )?(to|for) "
            r"(your )?questions?\b",
            r"\bquestion (comes|is coming|will come) from\b",
            r"\bfrom the line of\b",
            r"\byour line is (now )?(open|live)\b",
        )
    ),
    re.IGNORECASE,
)

FUTURE_QA_PATTERN = re.compile(
    r"\b(after|following|at the conclusion of|at the end of) (the |today's |our )?"
    r"(speakers?'? |prepared |management'?s? |formal )?(remarks|presentation)",
    re.IGNORECASE,
)

WORD_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class SplitResult:
    """Prepared-remarks and Q&A text for one call, with extraction diagnostics."""

    prepared_text: str
    qa_text: str
    method: str
    boundary_turn: int | None
    qa_turns: int
    prepared_turns: int

    @property
    def status(self) -> str:
        return "ok" if self.boundary_turn is not None else "no_boundary"


def is_operator(speaker: str | None) -> bool:
    return bool(speaker) and bool(OPERATOR_PATTERN.search(speaker))


def _starts_qa(text: str) -> bool:
    return bool(QA_START_PATTERN.search(text)) and not FUTURE_QA_PATTERN.search(text)


def find_qa_boundary(turns: Sequence[Mapping[str, str]]) -> tuple[int | None, str]:
    """Return the index of the first Q&A turn and the rule that located it.

    A boundary is accepted only after management has spoken, so the operator's
    introductory announcement of a later Q&A session is never treated as the start.
    """
    management_spoke = False
    for index, turn in enumerate(turns):
        speaker = turn.get("speaker") or ""
        text = turn.get("text") or ""
        if is_operator(speaker):
            if management_spoke and _starts_qa(text):
                return index, "operator_transition"
            continue
        if management_spoke and index > 1 and _starts_qa(text) and len(text) < 600:
            return index + 1, "moderator_transition"
        management_spoke = True
    return None, "none"


def split_call(turns: Sequence[Mapping[str, str]]) -> SplitResult:
    """Split structured speaker turns, dropping operator turns from both sections."""
    boundary, method = find_qa_boundary(turns)
    if boundary is None:
        prepared = [t for t in turns if not is_operator(t.get("speaker"))]
        qa: list[Mapping[str, str]] = []
    else:
        prepared = [t for t in turns[:boundary] if not is_operator(t.get("speaker"))]
        qa = [t for t in turns[boundary:] if not is_operator(t.get("speaker"))]
    return SplitResult(
        prepared_text="\n".join(t.get("text") or "" for t in prepared),
        qa_text="\n".join(t.get("text") or "" for t in qa),
        method=method,
        boundary_turn=boundary,
        qa_turns=len(qa),
        prepared_turns=len(prepared),
    )


def count_words(text: str) -> int:
    return len(WORD_PATTERN.findall(text))
