from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from network.html import WebHTMLParser


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


class SafeWebClient:
    def __init__(
        self,
        enabled: bool = False,
        timeout_seconds: float = 10.0,
        max_bytes: int = 1_000_000,
        allowed_domains: list[str] | None = None,
        allow_http: bool = False,
        allow_private_addresses: bool = False,
        allowed_ports: list[int] | None = None,
        search_url: str = "https://www.bing.com/search",
    ) -> None:
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.allowed_domains = [domain.casefold() for domain in (allowed_domains or [])]
        self.allow_http = allow_http
        self.allow_private_addresses = allow_private_addresses
        self.allowed_ports = allowed_ports or [80, 443]
        self.search_url = search_url
        self._opener = build_opener(NoRedirect())

    def _validate(self, url: str) -> None:
        if not self.enabled:
            raise PermissionError("联网功能默认关闭；请在配置中显式设置 network_enabled=true")
        parsed = urlsplit(url)
        if parsed.scheme not in ({"https", "http"} if self.allow_http else {"https"}):
            raise PermissionError("仅允许 HTTPS；HTTP 需在本地配置中单独开启")
        if parsed.username or parsed.password or not parsed.hostname:
            raise PermissionError("URL 不允许携带身份信息，且必须包含主机名")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port not in self.allowed_ports:
            raise PermissionError(f"不允许访问网络端口：{port}")
        domain = parsed.hostname.casefold()
        if self.allowed_domains and not any(
            domain == allowed or domain.endswith("." + allowed) for allowed in self.allowed_domains
        ):
            raise PermissionError(f"域名不在联网白名单中：{domain}")
        try:
            addresses = socket.getaddrinfo(domain, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ConnectionError(f"DNS 解析失败：{domain}") from exc
        if not self.allow_private_addresses:
            for address in addresses:
                ip = ipaddress.ip_address(address[4][0])
                if not ip.is_global:
                    raise PermissionError("禁止访问回环、内网、链路本地或其他非公网地址")

    def fetch(self, url: str, max_redirects: int = 3) -> dict[str, Any]:
        current = url
        for _ in range(max_redirects + 1):
            self._validate(current)
            request = Request(
                current,
                headers={"User-Agent": "LocalAI-Agent/0.2 (explicit-user-request)", "Accept": "text/html,text/plain,application/json"},
            )
            try:
                response = self._opener.open(request, timeout=self.timeout_seconds)
            except HTTPError as exc:
                if exc.code in {301, 302, 303, 307, 308} and exc.headers.get("Location"):
                    current = urljoin(current, exc.headers["Location"])
                    continue
                raise
            with response:
                status = getattr(response, "status", 200)
                if status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                    current = urljoin(current, response.headers["Location"])
                    continue
                payload = response.read(self.max_bytes + 1)
                if len(payload) > self.max_bytes:
                    raise ValueError(f"网页超过大小上限 {self.max_bytes} 字节")
                charset = response.headers.get_content_charset("utf-8")
                text = payload.decode(charset, errors="replace")
                content_type = response.headers.get_content_type()
            if content_type == "text/html":
                parser = WebHTMLParser(current)
                parser.feed(text)
                return {
                    "url": current, "title": parser.title, "text": parser.text,
                    "html": text, "links": parser.links, "content_type": content_type,
                }
            return {
                "url": current, "title": current, "text": text, "html": "",
                "links": [], "content_type": content_type,
            }
        raise ValueError("网页重定向次数超过限制")

    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        url = self.search_url + ("&" if "?" in self.search_url else "?") + urlencode({"q": query})
        page = self.fetch(url)
        if any(token in page["text"].casefold() for token in ("unfortunately, bots", "complete the following challenge", "人机验证")):
            raise ConnectionError("检索服务要求人机验证；系统不会绕过验证")
        if page["content_type"] != "text/html":
            return []
        parser = WebHTMLParser(page["url"])
        parser.feed(page["html"])
        return parser.search_results(limit)
