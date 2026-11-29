from __future__ import annotations

import re


STYLE_TERMS = {
    "watercolor": ("水彩", "watercolor"),
    "ink wash": ("水墨", "ink wash", "chinese ink"),
    "oil painting": ("油画", "oil painting"),
    "anime": ("动漫", "二次元", "anime"),
    "cartoon": ("卡通", "cartoon"),
    "cyberpunk": ("赛博朋克", "cyberpunk"),
    "sketch": ("素描", "线稿", "sketch", "line art"),
    "low poly": ("低多边形", "low poly", "low-poly"),
}


def normalize_style_name(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = re.sub(r"[\r\n\t]+", " ", value.strip())[:80]
    lowered = text.casefold().replace(" ", "").replace("_", "").replace("-", "")
    if lowered in {"pixel", "pixelart", "像素", "像素风", "像素画", "大色块"}:
        return "pixel_art"
    if lowered in {"natural", "realistic", "photo", "photorealistic", "写实", "自然", "自然风"}:
        return "natural"
    return text


def infer_style(text: str) -> str | None:
    lowered = text.casefold()
    if re.search(r"不要像素|不用像素|no pixel art|not pixel art", lowered):
        return "natural"
    if re.search(r"像素|大色块|pixel\s*art|pixelart|8-bit|16-bit", lowered):
        return "pixel_art"
    if re.search(r"写实|自然风|自然|照片|photorealistic|realistic|natural|photography", lowered):
        return "natural"
    for style, tokens in STYLE_TERMS.items():
        if any(token in lowered for token in tokens):
            return style
    return None
