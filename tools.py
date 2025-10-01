import asyncio
import json
from typing import Any, Callable, Dict, List

from web_search import web_search_sync, crawl_url


ToolSpec = Dict[str, Any]


def registry() -> Dict[str, Callable[..., Any]]:
    return {
        "web_search": lambda query: web_search_sync(query),
        "crawl_url": lambda url: json.dumps({"url": url, "markdown": _crawl(url)}),
    }


def specs() -> List[ToolSpec]:
    return [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web and return a mapping {url: markdown}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "crawl_url",
                "description": "Crawl a specific URL and return markdown content",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                },
            },
        },
    ]


def _crawl(url: str) -> str:
    return asyncio.run(crawl_url(url))
