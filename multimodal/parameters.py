from __future__ import annotations

import math
import re


CN_NUMBERS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
EN_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60,
}
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+|[零一二两三四五六七八九十]+|[a-z-]+)"


def _number(token: str) -> float:
    text = token.strip().casefold()
    try:
        return float(text)
    except ValueError:
        pass
    if text in CN_NUMBERS:
        return float(CN_NUMBERS[text])
    if text in EN_NUMBERS:
        return float(EN_NUMBERS[text])
    if "十" in text:
        prefix, suffix = text.split("十", 1)
        tens = CN_NUMBERS.get(prefix, 1) if prefix else 1
        ones = CN_NUMBERS.get(suffix, 0) if suffix else 0
        if (not prefix or prefix in CN_NUMBERS) and (not suffix or suffix in CN_NUMBERS):
            return float(tens * 10 + ones)
    raise ValueError(f"无法识别数字：{token!r}")


def parse_duration(value, label: str = "时长", minimum: float = 0.05, maximum: float = 7200.0) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label}必须是有限的正数，不能使用布尔值或空值")
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip().casefold().replace("钟", "")
        if text in {"a minute", "an minute", "one minute"}:
            seconds = 60.0
        elif text == "half a minute":
            seconds = 30.0
        else:
            combined = re.fullmatch(
                rf"(?:约|大约|差不多|~)?\s*({NUMBER})\s*(?:分钟|分|min|mins|minute|minutes|m)\s*"
                rf"(?:({NUMBER})\s*(?:秒|秒钟|s|sec|secs|second|seconds))?\s*(?:左右|上下|以内|以上)?",
                text,
            )
            if combined:
                seconds = _number(combined.group(1)) * 60 + (_number(combined.group(2)) if combined.group(2) else 0.0)
            else:
                match = re.fullmatch(
                    rf"(?:约|大约|差不多|~)?\s*({NUMBER})\s*"
                    rf"(秒|秒钟|s|sec|secs|second|seconds|分钟|分|min|mins|minute|minutes|m)?\s*(?:左右|上下|以内|以上)?",
                    text,
                )
                if not match:
                    raise ValueError(f"{label}格式不支持：{value!r}；请使用 10s、十秒、ten seconds 或 1分30秒")
                seconds = _number(match.group(1))
                if match.group(2) in {"分钟", "分", "min", "mins", "minute", "minutes", "m"}:
                    seconds *= 60.0
    else:
        raise ValueError(f"{label}必须是数字或带秒/分钟单位的文本")
    if not math.isfinite(seconds) or not minimum <= seconds <= maximum:
        raise ValueError(f"{label}必须位于 {minimum} 到 {maximum} 秒之间")
    return seconds


def parse_positive_int(value, label: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label}必须是正整数")
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)\s*(?:fps|帧|像素|px)?\s*", value, re.IGNORECASE)
        if not match:
            raise ValueError(f"{label}必须是正整数：{value!r}")
        value = match.group(1)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{label}必须是正整数")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{label}必须是正整数")
    return result
