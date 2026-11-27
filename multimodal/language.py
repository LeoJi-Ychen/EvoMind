from __future__ import annotations

import re


def target_language(text: str) -> str:
    lowered = text.casefold()
    if re.search(r"用英文|英语|英文版|in english|english version", lowered):
        return "en"
    if re.search(r"用中文|中文版|in chinese|chinese version", lowered):
        return "zh"
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[a-zA-Z]", text))
    if chinese and not latin:
        return "zh"
    if latin and not chinese:
        return "en"
    return "zh" if chinese >= max(1, latin // 20) else "en"


def matches_language(text: str, language: str) -> bool:
    if language == "zh":
        return bool(re.search(r"[\u4e00-\u9fff]", text))
    return bool(re.search(r"[a-zA-Z]", text)) and not re.search(r"[\u4e00-\u9fff]", text)
