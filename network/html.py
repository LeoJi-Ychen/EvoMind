from __future__ import annotations

import base64
import re
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urljoin, urlsplit


class WebHTMLParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[dict[str, str]] = []
        self._in_title = False
        self._ignored_depth = 0
        self._link: dict[str, str] | None = None
        self._bing_item = False
        self._bing_heading = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag in {"script", "style", "noscript", "svg"}:
            self._ignored_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "li" and "b_algo" in (attributes.get("class", "") or ""):
            self._bing_item = True
        if tag == "h2" and self._bing_item:
            self._bing_heading = True
        if tag == "a" and attributes.get("href") and self._ignored_depth == 0:
            href = attributes["href"] or ""
            link_class = attributes.get("class", "") or ""
            if self._bing_item and self._bing_heading:
                link_class += " b_algo_link"
            self._link = {"url": self._result_url(href), "text": "", "class": link_class}

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._ignored_depth:
            self._ignored_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag == "h2":
            self._bing_heading = False
        if tag == "li":
            self._bing_item = False
        if tag == "a" and self._link is not None:
            self._link["text"] = re.sub(r"\s+", " ", self._link["text"]).strip()
            if self._link["url"] and self._link["text"]:
                self.links.append(self._link)
            self._link = None

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        text = data.strip()
        if not text:
            return
        self.text_parts.append(text)
        if self._in_title:
            self.title_parts.append(text)
        if self._link is not None:
            self._link["text"] += text

    def _result_url(self, href: str) -> str:
        absolute = urljoin(self.base_url, href)
        parsed = urlsplit(absolute)
        if parsed.path.startswith("/l/"):
            target = parse_qs(parsed.query).get("uddg", [])
            if target:
                return unquote(target[0])
        if parsed.path.startswith("/ck/"):
            encoded = parse_qs(parsed.query).get("u", [""])[0]
            if encoded.startswith("a1"):
                try:
                    value = encoded[2:]
                    value += "=" * (-len(value) % 4)
                    return base64.urlsafe_b64decode(value).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    return absolute
        return absolute

    @property
    def title(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self.title_parts)).strip()

    @property
    def text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self.text_parts)).strip()

    def search_results(self, limit: int = 8) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        seen: set[str] = set()
        for link in self.links:
            url = link["url"]
            if urlsplit(url).scheme not in {"http", "https"} or url in seen:
                continue
            is_result = "result__a" in link["class"] or "b_algo_link" in link["class"]
            if not is_result:
                continue
            seen.add(url)
            results.append({"title": link["text"], "url": url, "snippet": ""})
            if len(results) >= limit:
                break
        return results
