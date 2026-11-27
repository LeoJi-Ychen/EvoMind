from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


def lexical_features(text: str) -> Counter[str]:
    normalized = re.sub(r"\s+", "", text.casefold())
    features: Counter[str] = Counter(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized))
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]", normalized))
    features.update(chinese[index : index + 2] for index in range(max(0, len(chinese) - 1)))
    return features


def lexical_similarity(left: str, right: str) -> float:
    left_features = lexical_features(left)
    right_features = lexical_features(right)
    if not left_features or not right_features:
        return 0.0
    common = set(left_features) & set(right_features)
    numerator = sum(left_features[key] * right_features[key] for key in common)
    left_norm = math.sqrt(sum(value * value for value in left_features.values()))
    right_norm = math.sqrt(sum(value * value for value in right_features.values()))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def ranked_matches(
    query: str,
    items: list[dict[str, Any]],
    text_keys: tuple[str, ...],
    limit: int = 3,
    threshold: float = 0.12,
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for item in items:
        text = " ".join(str(item.get(key, "")) for key in text_keys)
        score = lexical_similarity(query, text)
        if score >= threshold:
            ranked.append({**item, "relevance": round(score, 4)})
    ranked.sort(key=lambda item: item["relevance"], reverse=True)
    return ranked[:limit]
