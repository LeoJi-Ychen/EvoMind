from __future__ import annotations

from urllib.parse import urlsplit


class AuthorityEvaluator:
    TRUSTED_DOMAINS = {
        "who.int": 0.2, "nature.com": 0.18, "science.org": 0.18,
        "arxiv.org": 0.1, "wikipedia.org": 0.08, "github.com": 0.05,
        "docs.python.org": 0.2, "python.org": 0.15, "pytorch.org": 0.15,
        "learn.microsoft.com": 0.15, "developer.mozilla.org": 0.15,
        "w3.org": 0.2, "ietf.org": 0.2, "huggingface.co": 0.08,
    }

    def evaluate(
        self,
        url: str | None = None,
        source_type: str = "manual",
        has_citations: bool = False,
        has_publication_date: bool = False,
    ) -> dict:
        score = 0.65 if source_type == "user" else 0.55
        reasons = ["来源评分只是透明启发式指标，不等于事实为真"]
        if source_type in {"web", "web_search"}:
            score = 0.3
            parsed = urlsplit(url or "")
            domain = (parsed.hostname or "").casefold()
            if parsed.scheme == "https":
                score += 0.1
                reasons.append("使用 HTTPS：+0.10（只代表传输安全）")
            if domain.endswith(".gov") or domain.endswith(".edu") or ".gov." in domain or ".edu." in domain:
                score += 0.22
                reasons.append("政府或教育域名：+0.22")
            for trusted, addition in self.TRUSTED_DOMAINS.items():
                if domain == trusted or domain.endswith("." + trusted):
                    score += addition
                    reasons.append(f"已知来源域名 {trusted}：+{addition:.2f}")
                    break
            if has_citations:
                score += 0.1
                reasons.append("页面包含引用线索：+0.10")
            if has_publication_date:
                score += 0.05
                reasons.append("页面包含日期线索：+0.05")
        else:
            reasons.append("用户或人工来源仍需独立证据验证")
        return {"score": round(max(0.0, min(score, 1.0)), 3), "reasons": reasons}
