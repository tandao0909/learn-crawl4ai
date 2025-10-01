import json
import threading
from ddgs import DDGS
import asyncio

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from openai import OpenAI
from config import OPENAI_API_KEY, MODEL, MAX_TOKENS, TEMPERATURE


def _build_summary_messages(markdown: str, url: str, query: str | None) -> list[dict]:
    system_prompt = """
You are a precise research assistant. Summarize web page content faithfully and concisely.
Use only the provided content; do not speculate. Prefer concrete facts, figures, entities, and dates.
If a user query is provided, craft a query-focused summary that directly answers the query using evidence
from the content.
"""

    if query:
        instructions = """
Output format:
1) 2–3 sentence direct answer to the user query.
2) 4–8 bullet points of key supporting facts from the page (short quotes only when essential).
3) Optional 'Caveats' bullet list for ambiguities or missing info.
"""
    else:
        instructions = """
Output format:
1) 2–3 sentence overview of the page.
2) 4–8 bullet points capturing key topics, entities, numbers, and takeaways.
3) Optional 'Caveats' bullet list for ambiguities or missing info.
"""

    user_content = f"""
Source URL: {url}
{"User Query: " + query if query else ""}
----
Page content (markdown):
{markdown}
    """

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instructions + "\n" + user_content},
    ]


def _summarize_sync(markdown: str, url: str, query: str | None) -> str:
    if not OPENAI_API_KEY:
        return ""
    client = OpenAI(api_key=OPENAI_API_KEY)
    messages = _build_summary_messages(markdown, url, query)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=min(MAX_TOKENS, 600),
    )
    content = resp.choices[0].message.content or ""
    return content.strip()


async def summarize_markdown(markdown: str, url: str, query: str | None) -> str:
    return await asyncio.to_thread(_summarize_sync, markdown, url, query)


async def web_search(query: str):
    urls: list[dict] = DDGS().text(query, backend="google")
    links = [u["href"] for u in urls if "href" in u]
    results = await asyncio.gather(*(crawl_url(link, query=query) for link in links))
    return dict(zip(links, results))


async def crawl_url(url: str, query: str | None = None) -> str:
    markdown_generator = DefaultMarkdownGenerator(
        options={
            "ignore_links": True,
            "ignore_images": True,
        }
    )
    config = CrawlerRunConfig(markdown_generator=markdown_generator)
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url, config=config)
        if result.success:
            markdown = result.markdown
            summary = await summarize_markdown(markdown, url, query)
            if summary:
                return f"Summary\n\n{summary}\n\n---\nFull content\n\n{markdown}"
            return markdown
        else:
            print(f"Failed to crawl {url}")
            return ""


def web_search_sync(query: str):
    """Synchronous wrapper for `web_search`.

    - If no event loop is running, uses `asyncio.run`.
    - If an event loop is running (e.g., in notebooks or async apps),
      runs the coroutine on a dedicated thread with its own event loop,
      and blocks until completion.
    """
    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False

    if not running:
        return asyncio.run(web_search(query))

    result_holder = {}
    error_holder = {}

    def _runner():
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            result_holder["result"] = loop.run_until_complete(web_search(query))
        except Exception as exc:  # noqa: BLE001 - we re-raise after joining
            error_holder["error"] = exc
        finally:
            loop.close()

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()

    if "error" in error_holder:
        raise error_holder["error"]
    return result_holder.get("result")


if __name__ == "__main__":
    # results = web_search_sync("Flux Kontext Dev prompting guide")

    # with open("results.json", "w") as f:
    #     json.dump(results, f)
    results = asyncio.run(crawl_url("https://www.twitch.tv/"))
    print(results)
