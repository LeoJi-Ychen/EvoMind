from __future__ import annotations

import re
from typing import Any


CHICKEN_WORDS = re.compile(r"\b(?:chicken|chickens|rooster|roosters|hen|hens)\b", re.IGNORECASE)
CHICKEN_ABSENCE = re.compile(
    r"\b(?:no|not|without)\s+(?:visible\s+|any\s+|a\s+)?"
    r"(?:chicken|chickens|rooster|roosters|hen|hens|bird|birds)\b"
    r"|没有鸡|不是鸡|无鸡",
    re.IGNORECASE,
)
HUMAN_ABSENCE = re.compile(
    r"\b(?:no|not|without)\s+(?:visible\s+|any\s+|a\s+)?"
    r"(?:person|people|human|humans|woman|man|women|men)\b"
    r"|没有人物|没有人",
    re.IGNORECASE,
)
HUMAN_PRESENCE = re.compile(
    r"\b(?:one\s+person|single\s+person|one\s+adult|person\s+visible|"
    r"one\s+woman|one\s+man|woman|man|human)\b|人物|女人|男人",
    re.IGNORECASE,
)
MULTIPLE_HUMANS = re.compile(
    r"\b(?:multiple\s+people|two\s+people|three\s+people|multiple\s+humans)\b|多个人|两个人",
    re.IGNORECASE,
)


def is_chicken_prompt(text: str) -> bool:
    return "鸡" in text or bool(CHICKEN_WORDS.search(text))


def evaluate_subject_analysis(analysis: str, chicken: bool, group_subject: bool) -> dict[str, Any]:
    lowered = analysis.casefold()
    if chicken:
        absence = CHICKEN_ABSENCE
        positive_pattern = CHICKEN_WORDS
        scope = "species_check_not_full_quality_proof"
    else:
        absence = HUMAN_ABSENCE
        positive_pattern = HUMAN_PRESENCE
        scope = "human_count_and_anatomy_warning_not_aesthetic_quality_proof"
    negative = bool(absence.search(lowered))
    positive_text = absence.sub(" ", lowered)
    positive = bool(positive_pattern.search(positive_text))
    multiple = bool(MULTIPLE_HUMANS.search(positive_text)) if not chicken else False
    if multiple and not group_subject:
        negative = True
    elif multiple and group_subject:
        positive = True
    conflict = negative and positive
    status = "review" if conflict else "failed" if negative else "passed" if positive else "review"
    return {
        "status": status,
        "analysis": analysis,
        "scope": scope,
        "count_conflict": conflict,
        "negative_evidence": negative,
        "positive_evidence": positive,
    }
