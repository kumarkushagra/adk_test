import httpx
from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator


class InternetSearch:
    """Internet search (SearXNG) and webpage reading (Crawl4AI) tools."""

    def __init__(
        self,
        searxng_url: str = "http://localhost:8080",
        language: str = "en",
        safesearch: int = 1,
        max_page_chars: int = 3500,
    ) -> None:
        self.searxng_url = searxng_url.rstrip("/")
        self.language = language
        self.safesearch = safesearch
        self.max_page_chars = max_page_chars

    def search_web(
        self,
        query: str,
        max_results: int = 10,
    ) -> list[dict[str, str]]:
        """Search the web using the local SearXNG instance.

        Args:
            query: Text search query.
            max_results: Maximum number of results to return. Defaults to 10.

        Returns:
            List of dictionaries containing title, url, and snippet.
        """
        try:
            resp = httpx.get(
                f"{self.searxng_url}/search",
                params={
                    "q": query,
                    "format": "json",
                    "language": self.language,
                    "safesearch": self.safesearch,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            raw_results = resp.json().get("results", [])[:max_results]
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", "")[:250],
                }
                for r in raw_results
            ]
        except Exception as e:
            return [{"error": f"Search failed: {e}"}]

    async def read_webpage(self, url: str) -> str:
        """Fetch a webpage (including JS-rendered content) and return it as Markdown.

        Args:
            url: The full URL of the webpage to read.

        Returns:
            Cleaned Markdown content of the webpage, or an error message if it fails.
        """
        browser_config = BrowserConfig(
            headless=True,
            enable_stealth=True,
            user_agent_mode="random",
            java_script_enabled=True,
            ignore_https_errors=True,
            verbose=False,
        )
        run_config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            wait_until="domcontentloaded",
            delay_before_return_html=2.0,
            page_timeout=30000,
            scan_full_page=True,
            scroll_delay=0.3,
            max_scroll_steps=5,
            magic=True,
            simulate_user=True,
            override_navigator=True,
            remove_overlay_elements=True,
            remove_consent_popups=True,
            exclude_all_images=True,
            max_retries=2,
            markdown_generator=DefaultMarkdownGenerator(
                content_filter=PruningContentFilter(
                    threshold=0.45,
                    threshold_type="fixed",
                )
            ),
            verbose=False,
        )

        try:
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(url=url, config=run_config)

            if not result.success:
                return f"Failed to read {url}: {result.error_message}"

            md = ""
            if result.markdown:
                md = result.markdown.fit_markdown or result.markdown.raw_markdown or ""

            if not md.strip():
                return f"No readable content extracted from {url}."

            if len(md) > self.max_page_chars:
                return md[: self.max_page_chars] + "\n\n[Truncated]"
            return md
        except Exception as e:
            return f"Error reading {url}: {e}"


if __name__ == "__main__":
    import asyncio
    import json

    internet = InternetSearch()

    print("=== Web Search ===")
    results = internet.search_web("CDC flu symptoms", max_results=3)
    print(json.dumps(results, indent=2))

    if results and "url" in results[0]:
        first_url = results[0]["url"]
        print(f"\n=== Reading Webpage: {first_url} ===")
        content = asyncio.run(internet.read_webpage(first_url))
        print(content[:1500])
