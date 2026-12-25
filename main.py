"""
Sync OptiSigns help center articles to an OpenAI Vector Store.

The program runs in two stages:
    Stage 1: Download articles from Zendesk and save them as Markdown files.
    Stage 2: Upload new or changed Markdown files to an OpenAI Vector Store.

Progress is saved in data/sync_state.json, so the next run only processes
articles that are new or changed.
"""

import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("opti-kb-sync")

# ============================================================
# Config
# ============================================================

# Zendesk help center
BASE_URL = "https://support.optisigns.com"
ARTICLES_URL = (
    f"{BASE_URL}/api/v2/help_center/en-us/articles.json"
    "?sort_by=updated_at&sort_order=desc&page[size]=100&include=sections"
)

# Local files
OUTPUT_DIR = Path("data") / "articles_md"
STATE_FILE = Path("data") / "sync_state.json"
LAST_RUN_FILE = Path("data") / "last_run.json"

# How files are grouped and split into chunks
MAX_TOKENS_PER_CHUNK = 512
MAX_OVERLAP_TOKENS = 64

# HTML parts that are not article content
UNWANTED_SELECTORS = [
    "nav", "body > header", "footer", "aside", "script", "style", "noscript",
    "iframe", ".ad", ".ads", ".advertisement", ".sidebar", ".breadcrumbs",
    ".article-votes", ".article-relatives", ".share-buttons",
]

# ============================================================
# Sync state (load and save progress between runs)
#
# The state remembers which articles were already processed, so the
# next run can skip the ones that did not change. It is stored in
# STATE_FILE and looks like this:
#     {"last_run": ..., "articles": {"<article id>": {"hash": ..., ...}}}
# ============================================================

def load_state() -> dict:
    """Load the saved state, or return an empty state on the first run."""
    if STATE_FILE.exists():
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"last_run": None, "articles": {}}


def save_json_atomic(path: Path, data: dict) -> None:
    """
    Save data to a JSON file safely.

    We write to a temporary file first and then rename it. If the program
    stops while writing, the old file is not damaged.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp_file.replace(path)


def save_state(state: dict) -> None:
    """Save the sync state to disk."""
    save_json_atomic(STATE_FILE, state)



class CleanMarkdownConverter(MarkdownConverter):
    """HTML to Markdown converter with custom rules for code blocks and links."""

    def convert_pre(self, el, text, parent_tags):
        """Convert a <pre> tag to a fenced code block, keeping its language."""
        language = ""
        code = el.find("code")
        if code and code.get("class"):
            # The language is stored as a CSS class, e.g. "language-python"
            for class_name in code.get("class"):
                if class_name.startswith("language-"):
                    language = class_name.replace("language-", "")
                    break

        raw_code = el.get_text().strip()
        return f"\n```{language}\n{raw_code}\n```\n\n"

    def convert_a(self, el, text, parent_tags):
        """Convert an <a> tag to a Markdown link, keeping relative links as they are."""
        href = (el.get("href") or "").strip()
        label = (text or "").strip()

        # A link without text is useless in Markdown, so remove it
        if not label:
            return ""

        if is_relative_link(href):
            return f"[{label}]({href})"

        # Use the default rule for all other links
        return super().convert_a(el, text, parent_tags)

def is_relative_link(href: str) -> bool:
    """Return True if the link points to a page on the same site, e.g. "/hc/page"."""
    if not href:
        return False
    if href.startswith(("//", "#", "mailto:", "tel:", "javascript:")):
        return False
    return "://" not in href


def clean_html_to_markdown(html_content: str) -> str:
    """Remove unwanted HTML parts and convert the rest to Markdown."""
    if not html_content:
        return ""

    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup.select(", ".join(UNWANTED_SELECTORS)):
        # A tag has no parent if it was already removed from the page
        if tag.parent:
            tag.decompose()

    converter = CleanMarkdownConverter(heading_style="ATX", bullets="-")
    markdown = converter.convert_soup(soup)

    # Replace 3 or more line breaks with 2
    return re.sub(r"\n{3,}", "\n\n", markdown).strip()

def slugify(text: str) -> str:
    """Make text safe for file names, e.g. "Hello World!" -> "hello-world"."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")


def sha256_text(text: str) -> str:
    """Return the SHA-256 hash of a text. Used to detect changed content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_utc_time() -> str:
    """Return the current UTC time as text, e.g. "2025-01-31T08:30:00Z"."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def request_with_retry(url: str, max_retries: int = 5, timeout: int = 20) -> requests.Response:
    """
    Send a GET request. If the server says "too many requests" (429), wait and retry.

    Raises requests.HTTPError for other HTTP errors, or when all retries are used.
    """
    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, timeout=timeout)

        if resp.status_code != 429:
            resp.raise_for_status()
            return resp

        # The server tells us how many seconds to wait
        retry_after = int(resp.headers.get("Retry-After", 10))
        logger.warning(
            "Rate limited (429). Waiting %ds before retrying (attempt %d/%d)...",
            retry_after, attempt, max_retries,
        )
        time.sleep(retry_after)

    raise requests.HTTPError(f"Still rate limited (429) after {max_retries} attempts: {url}")

def fetch_all_articles() -> tuple:
    """
    Download all published articles, page by page.

    Returns two values:
        articles: list of article dicts (drafts and empty articles are skipped)
        sections_map: dict of section id -> section name
    """
    articles = []
    sections_map = {}
    url = ARTICLES_URL

    while url:
        data = request_with_retry(url).json()

        for section in data.get("sections", []):
            section_id = section["id"]
            sections_map[section_id] = section.get("name", f"section-{section_id}").strip()

        for article in data.get("articles", []):
            is_draft = article.get("draft")
            has_body = article.get("body")
            if has_body and not is_draft:
                articles.append(article)

        # Go to the next page. The loop stops when there is no next page.
        links = data.get("links") or {}
        url = links.get("next") or data.get("next_page")

    return articles, sections_map

def build_article_markdown(article: dict, sec_name: str, clean_md: str) -> str:
    """Build the full file text: metadata block, title, then article content."""
    title = article["title"].strip()

    # Double quotes must be escaped inside the metadata block
    safe_title = title.replace('"', '\\"')
    safe_section = sec_name.replace('"', '\\"')

    return (
        f"---\n"
        f'title: "{safe_title}"\n'
        f'section: "{safe_section}"\n'
        f"section_id: {article.get('section_id', 0)}\n"
        f"article_url: {article['html_url']}\n"
        f"updated_at: {article.get('updated_at', '')}\n"
        f"---\n\n"
        f"# {title}\n\n"
        f"{clean_md}\n"
    )

def write_article_file(article: dict, sec_name: str, known_articles: dict) -> str:
    """
    Save one article as a Markdown file and update its entry in known_articles.

    Returns "added", "updated" or "skipped".
    """
    article_id = str(article["id"])
    sec_id = article.get("section_id", 0)
    updated_at = article.get("updated_at", "")

    # File path: <section>/<title>-<article id>.md
    sec_slug = slugify(sec_name) or f"section-{sec_id}"
    title_slug = slugify(article["title"].strip())[:60]
    file_slug = f"{title_slug}-{article_id}"
    filepath = OUTPUT_DIR / sec_slug / f"{file_slug}.md"

    clean_md = clean_html_to_markdown(article["body"])
    content_hash = sha256_text(clean_md)

    # Skip the article if nothing changed since the last run
    prev = known_articles.get(article_id)
    if prev is not None and filepath.exists():
        same_content = prev.get("hash") == content_hash
        same_date = prev.get("updated_at") == updated_at
        if same_content and same_date:
            return "skipped"

    filepath.parent.mkdir(parents=True, exist_ok=True)
    full_markdown = build_article_markdown(article, sec_name, clean_md)
    filepath.write_text(full_markdown, encoding="utf-8")

    # Copy the old entry first, to keep its OpenAI fields (file id, uploaded hash)
    entry = dict(prev) if prev else {}
    entry["slug"] = file_slug
    entry["section"] = sec_slug
    entry["section_name"] = sec_name
    entry["section_id"] = sec_id
    entry["url"] = article["html_url"]
    entry["updated_at"] = updated_at
    entry["hash"] = content_hash
    known_articles[article_id] = entry

    if prev:
        logger.info("  [UPDATED] %s/%s.md", sec_slug, file_slug)
        return "updated"

    logger.info("  [ADDED] %s/%s.md", sec_slug, file_slug)
    return "added"

def remove_old_local_files(known_articles: dict) -> None:
    """
    Delete old Markdown files left behind when an article gets a new title or section.

    Files of articles that are not in known_articles are kept.
    """
    for md_path in sorted(OUTPUT_DIR.rglob("*.md")):
        article_id = md_path.stem.rsplit("-", 1)[-1]
        entry = known_articles.get(article_id, {})
        if not entry.get("slug") or not entry.get("section"):
            continue

        current_path = OUTPUT_DIR / entry["section"] / f"{entry['slug']}.md"
        if md_path != current_path and current_path.exists():
            md_path.unlink()
            logger.info("  [REMOVED OLD FILE] %s", md_path.relative_to(OUTPUT_DIR))

def run_scraper(state: dict) -> dict:
    """
    Run stage 1: download all articles and save them as Markdown files.

    Returns the number of added, updated and skipped articles.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    known_articles = state.setdefault("articles", {})
    last_run = state.get("last_run")

    logger.info("STAGE 1: Fetching articles (since=%s)...", last_run or "beginning")
    articles, sections_map = fetch_all_articles()

    counts = {"added": 0, "updated": 0, "skipped": 0}
    for article in articles:
        sec_id = article.get("section_id", 0)
        sec_name = sections_map.get(sec_id, f"section-{sec_id}")
        status = write_article_file(article, sec_name, known_articles)
        counts[status] += 1

    remove_old_local_files(known_articles)
    save_state(state)
    logger.info(
        "STAGE 1 DONE | added=%d | updated=%d | skipped=%d | total=%d",
        counts["added"], counts["updated"], counts["skipped"], len(known_articles),
    )
    return counts

def main() -> int:

    """
    Returns the exit code: 0 if everything worked, 1 if there was an error.
    """

    state = load_state()
    try:
        scrape_counts = run_scraper(state)
    except requests.RequestException as exc:
        logger.error("Network error while fetching articles: %s", exc)
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
