"""Research tools: find an account's pages and read them.

Both tools read from a recorded page corpus (data/corpus/*.json) so a run is
reproducible and the demo needs no network. The corpus is a snapshot: each
record keeps the url, title, page text and the citable fact spans. Swap
Corpus for LiveResearch to hit the real web.
"""

from __future__ import annotations

import json
import typing
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from sdr_agent.tools.registry import RetryableToolError, TerminalToolError


@dataclass
class SearchCompanyArgs:
    name: str


@dataclass
class FetchPageArgs:
    url: str


@dataclass
class Page:
    url: str
    title: str
    text: str
    facts: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"url": self.url, "title": self.title, "text": self.text, "facts": self.facts}


class Corpus:
    """The recorded pages, keyed by company slug."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._companies: dict[str, dict] = {}
        self._attempts: dict[str, int] = {}
        for path in sorted(self.root.glob("*.json")):
            record = json.loads(path.read_text())
            record["slug"] = path.stem
            self._companies[path.stem] = record

    def search(self, name: str) -> dict:
        needle = name.strip().lower()
        exact = [c for c in self._companies.values() if c["name"].lower() == needle]
        partial = [c for c in self._companies.values() if needle in c["name"].lower()]
        matches = exact or partial
        if not matches:
            raise TerminalToolError(
                f"no pages indexed for {name!r}",
                code="not_found",
                hint="the account is not in the corpus",
            )
        record = matches[0]
        return {
            "company": record["name"],
            "slug": record["slug"],
            "urls": [page["url"] for page in record["pages"]],
        }

    def page(self, url: str) -> dict:
        for record in self._companies.values():
            for page in record["pages"]:
                if page["url"] == url:
                    attempt = self._attempts.get(url, 0) + 1
                    self._attempts[url] = attempt
                    simulate = page.get("simulate") or {}
                    if simulate.get("fail_first_attempt") and attempt == 1:
                        raise RetryableToolError(
                            f"{url} returned HTTP {simulate.get('status', 503)}",
                            code="http_5xx",
                            hint="recorded as a transient failure in the corpus fixture",
                        )
                    return page
        raise TerminalToolError(f"page not found: {url}", code="not_found")


class LiveResearch:
    """The same two operations against the live web. Not used by the demo runs."""

    def __init__(self, index: dict[str, list[str]] | None = None, timeout: float = 10.0) -> None:
        self.index = index or {}
        self.timeout = timeout

    def search(self, name: str) -> dict:
        urls = self.index.get(name.strip().lower(), [])
        if not urls:
            raise TerminalToolError(f"no urls configured for {name!r}", code="not_found")
        return {"company": name, "slug": name.lower().replace(" ", "-"), "urls": urls}

    def page(self, url: str) -> dict:
        request = urllib.request.Request(url, headers={"User-Agent": "outreach-agent/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                html = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            if error.code >= 500 or error.code == 429:
                raise RetryableToolError(f"{url} returned HTTP {error.code}", code="http_5xx") from None
            raise TerminalToolError(f"{url} returned HTTP {error.code}", code="http_4xx") from None
        except (urllib.error.URLError, TimeoutError) as error:
            raise RetryableToolError(f"{url} unreachable: {error}", code="network") from None
        return {"url": url, "title": url, "text": html, "facts": []}


def build_research_tools(corpus: typing.Any) -> list:
    """Wires the corpus (or live client) into registry tool specs."""
    from sdr_agent.tools.registry import ToolSpec

    return [
        ToolSpec(
            name="search_company",
            description="Find the indexed pages for a company by name. Returns urls to read.",
            args_type=SearchCompanyArgs,
            handler=lambda args: corpus.search(args.name),
        ),
        ToolSpec(
            name="fetch_page",
            description="Read one page by url. Returns title, text and the citable fact spans.",
            args_type=FetchPageArgs,
            handler=lambda args: corpus.page(args.url),
        ),
    ]
