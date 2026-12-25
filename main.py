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

import io
import requests
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

# ============================================================
# Logging
# ============================================================

log_buffer = io.StringIO()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.StreamHandler(log_buffer)],
)
logger = logging.getLogger("opti-kb-sync")


def publish_log() -> None:
    """Publish the log of this run to a public Gist, if it is configured."""
    gist_id = os.environ.get("GIST_ID", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not gist_id or not token:
        return
    try:
        resp = requests.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={"files": {"daily-job-log.txt": {"content": log_buffer.getvalue()}}},
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Could not publish the log: %s", exc)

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

# OpenAI API
OPENAI_API_KEY = os.environ.get("API_KEY", "").strip()
STORE_DISPLAY_NAME = "optisigns-vector-store_v8"
BASE_API = "https://api.openai.com/v1"
HEADERS = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "OpenAI-Beta": "assistants=v2",
}

# How often, and for how long, we check whether a batch is finished
BATCH_POLL_INTERVAL_SECONDS = 6
BATCH_POLL_TIMEOUT_SECONDS = 600  # 10 min per batch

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

# ============================================================
# Stage 1: Download Zendesk articles and save them as Markdown
# ============================================================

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

# ============================================================
# Stage 2: Upload Markdown files to the OpenAI Vector Store
# ============================================================

def get_all_items(url: str, params: dict) -> list:
    """Get a list from the OpenAI API, page by page, and return all its items."""
    items = []
    page_params = dict(params)

    while True:
        resp = requests.get(url, headers=HEADERS, params=page_params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        items.extend(data.get("data", []))

        # Ask for the next page, starting after the last item we received
        last_id = data.get("last_id")
        if not data.get("has_more") or not last_id:
            return items
        page_params["after"] = last_id

def get_article_id(file_name: str) -> str:
    """Return the article id at the end of a file name, e.g. "my-title-123.md" -> "123"."""
    return Path(file_name).stem.rsplit("-", 1)[-1]

def upload_raw_file(md_path: Path, session: requests.Session) -> str:
    """Upload one Markdown file to OpenAI and return its new file id."""
    with open(md_path, "rb") as f:
        resp = session.post(
            f"{BASE_API}/files",
            headers=HEADERS,
            files={"file": (md_path.name, f, "text/markdown")},
            data={"purpose": "assistants"},
            timeout=60,
        )
    resp.raise_for_status()
    return resp.json()["id"]

def upload_md_to_store(
    md_path: Path,
    entry: dict,
    session: requests.Session,
    state: dict,
) -> str:
    """
    Return the OpenAI file id for one article, uploading the file only if needed.

    Old and new content are compared by hash, never by file name, because the
    file name stays the same when the content changes. There are two cases:
        RESUMED:  a previous run uploaded this content but did not attach it
        UPLOADED: the content is new or changed, so we upload it now
    """
    display_path = md_path.relative_to(OUTPUT_DIR)
    current_hash = entry["hash"]
    previous_file_id = entry.get("openai_file_id")

    # Case 1: continue the work of a previous run
    if previous_file_id and entry.get("openai_pending_hash") == current_hash:
        logger.info("  [RESUMED] %s -> %s", display_path, previous_file_id)
        return previous_file_id

    # Case 2: upload the file
    logger.info("Uploading %s ...", display_path)
    file_id = upload_raw_file(md_path, session)

    # Remember the old version. It is removed after the new one is attached.
    if previous_file_id:
        entry.setdefault("openai_old_file_ids", []).append(previous_file_id)

    # Save now, so the next run can resume if the program stops before attaching
    entry["openai_file_id"] = file_id
    entry["openai_pending_hash"] = current_hash
    save_state(state)

    logger.info("  [UPLOADED] %s -> %s", display_path, file_id)
    return file_id


def find_store_by_name(name: str) -> str:
    """Return the id of the newest Vector Store with this name, or "" if there is none."""
    # OpenAI returns the newest stores first
    for store in get_all_items(f"{BASE_API}/vector_stores", {"limit": 100}):
        if store.get("name") == name:
            return store["id"]
    return ""

def clear_upload_info(state: dict) -> None:
    """Forget everything about past uploads, so all articles are uploaded again."""
    state.pop("openai_store_id", None)
    for entry in state["articles"].values():
        entry.pop("openai_file_id", None)
        entry.pop("openai_uploaded_hash", None)
        entry.pop("openai_pending_hash", None)
        entry.pop("openai_old_file_ids", None)

def mark_store_files_as_old(store_id: str, state: dict) -> None:
    """
    Mark the files already in the Vector Store as old versions.

    Each one is removed after the new version of its article is attached, so
    the store has no duplicates. Files of unknown articles are not touched.
    """
    store_files = get_all_items(f"{BASE_API}/vector_stores/{store_id}/files", {"limit": 100})
    if not store_files:
        return

    # Files in a store have no name, so we look up the names in the list of all files
    file_names = {}
    for item in get_all_items(f"{BASE_API}/files", {"purpose": "assistants"}):
        file_names[item["id"]] = item.get("filename") or ""

    for item in store_files:
        file_id = item["id"]
        # The file name ends with the article id: <title>-<article id>.md
        article_id = Path(file_names.get(file_id, "")).stem.rsplit("-", 1)[-1]
        entry = state["articles"].get(article_id)
        if entry is not None:
            entry.setdefault("openai_old_file_ids", []).append(file_id)

def estimate_chunks(text: str, max_tokens: int, overlap_tokens: int) -> int:
    """
    Estimate how many chunks a text will be split into (only for logging).

    We assume that 1 token is about 4 characters of English Markdown.
    """
    est_tokens = max(1, len(text) // 4)
    if est_tokens <= max_tokens:
        return 1

    # Chunks overlap, so each chunk after the first adds only `step` new tokens
    step = max(1, max_tokens - overlap_tokens)
    remaining_tokens = est_tokens - max_tokens
    extra_chunks = (remaining_tokens + step - 1) // step  # division, rounded up
    return 1 + extra_chunks

def upload_changed_files(md_files: list, state: dict, result: dict, failed_names: list) -> list:
    """
    Upload every new or changed file. Files already in the store are skipped.

    Updates result and failed_names directly.
    Returns a list of dicts, one for each file to attach to the Vector Store.
    """
    articles_state = state["articles"]
    pending_items = []

    with requests.Session() as session:
        for md_path in md_files:
            article_id = get_article_id(md_path.name)
            entry = articles_state.setdefault(article_id, {})

            # Skip if this exact content (same hash) is already in the Vector Store
            if entry.get("hash") and entry.get("openai_uploaded_hash") == entry["hash"]:
                result["skipped"] += 1
                continue

            # If one file fails, log the error and continue with the next file
            try:
                text = md_path.read_text(encoding="utf-8")

                # Files that did not come from stage 1 have no hash yet
                if not entry.get("hash"):
                    entry["hash"] = sha256_text(text)

                chunks = estimate_chunks(text, MAX_TOKENS_PER_CHUNK, MAX_OVERLAP_TOKENS)
                
                file_id = upload_md_to_store(md_path, entry, session, state)
                pending_items.append({
                    "article_id": article_id,
                    "file_id": file_id,
                    "file_name": md_path.name,
                    "hash": entry["hash"],
                    "chunks": chunks,
                })
            except Exception as exc:
                result["failed"] += 1
                failed_names.append(md_path.name)
                logger.error("Failed to upload %s: %s", md_path.name, exc)

    return pending_items

def split_into_batches(items: list, batch_size: int) -> list:
    """Split a list into smaller lists, e.g. [1, 2, 3] with size 2 -> [[1, 2], [3]]."""
    batches = []
    for start in range(0, len(items), batch_size):
        batches.append(items[start:start + batch_size])
    return batches

def attach_file_batch(store_id: str, file_ids: list) -> dict:
    """Add a group of uploaded files to the Vector Store and return the batch info."""
    resp = requests.post(
        f"{BASE_API}/vector_stores/{store_id}/file_batches",
        headers={**HEADERS, "Content-Type": "application/json"},
        json={
            "file_ids": file_ids,
            "chunking_strategy": {
                "type": "static",
                "static": {
                    "max_chunk_size_tokens": MAX_TOKENS_PER_CHUNK,
                    "chunk_overlap_tokens": MAX_OVERLAP_TOKENS,
                },
            },
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()

def polling_files_in_batch(store_id: str, batch_id: str) -> dict:
    """
    Check the batch again and again until OpenAI finishes processing it.

    Returns the final batch info. Raises TimeoutError if it takes too long.
    """
    url = f"{BASE_API}/vector_stores/{store_id}/file_batches/{batch_id}"
    deadline = time.monotonic() + BATCH_POLL_TIMEOUT_SECONDS

    while True:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status")
        counts = data.get("file_counts", {})

        logger.info(
            "  Batch %s status=%s | completed=%d in_progress=%d failed=%d cancelled=%d",
            batch_id,
            status,
            counts.get("completed", 0),
            counts.get("in_progress", 0),
            counts.get("failed", 0),
            counts.get("cancelled", 0),
        )

        if status != "in_progress":
            return data
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Batch {batch_id} timed out after {BATCH_POLL_TIMEOUT_SECONDS}s")
        time.sleep(BATCH_POLL_INTERVAL_SECONDS)

def get_files_in_batch(store_id: str, batch_id: str) -> dict:
    """Return all files of a batch, as a dict of file id -> file info."""
    url = f"{BASE_API}/vector_stores/{store_id}/file_batches/{batch_id}/files"
    results = {}
    for item in get_all_items(url, {"limit": 100}):
        results[item["id"]] = item
    return results

def record_batch_results(
    batch_items: list,
    files: dict,
    batch_id: str,
    articles_state: dict,
    result: dict,
    failed_names: list,
) -> tuple:
    """
    Check the final status of each file in a batch and update the article entries.

    Updates result and failed_names directly.
    Returns two values: number of successful files, number of failed files.
    """
    batch_ok = 0
    batch_fail = 0

    for item in batch_items:
        file_id = item["file_id"]
        file_name = item["file_name"]
        file_info = files.get(file_id, {})
        file_status = file_info.get("status")

        if file_status == "completed":
            # Mark this content as uploaded, so the next run skips it
            entry = articles_state[item["article_id"]]
            entry["openai_uploaded_hash"] = item["hash"]
            entry.pop("openai_pending_hash", None)
            result["uploaded"] += 1
            result["est_chunks"] += item["chunks"]
            batch_ok += 1
        else:
            err_detail = file_info.get("last_error") or f"status={file_status}"
            result["failed"] += 1
            failed_names.append(f"{file_name} ({err_detail})")
            batch_fail += 1
            logger.error(
                "  File failed in batch %s: %s (%s) -> %s",
                batch_id, file_name, file_id, err_detail,
            )

    return batch_ok, batch_fail

def attach_all_batches(
    store_id: str,
    pending_items: list,
    state: dict,
    result: dict,
    failed_names: list,
) -> None:
    """
    Attach the uploaded files to the Vector Store, one batch at a time.

    Updates state, result and failed_names directly.
    """
    MAX_FILES_PER_BATCH = 50
    batches = split_into_batches(pending_items, MAX_FILES_PER_BATCH)
    total_batches = len(batches)
    logger.info("Total batches to attach: %d (batch_size=%d)", total_batches, MAX_FILES_PER_BATCH)

    for batch_number, batch_items in enumerate(batches, start=1):
        remaining_batches = total_batches - batch_number
        file_ids = [item["file_id"] for item in batch_items]

        # If one batch fails, log the error and continue with the next batch
        try:
            logger.info(
                "Attaching batch %d/%d (%d files) to %s ...",
                batch_number, total_batches, len(file_ids), store_id,
            )
            batch_id = attach_file_batch(store_id, file_ids)["id"]
            final_batch = polling_files_in_batch(store_id, batch_id)
            files = get_files_in_batch(store_id, batch_id)

            batch_ok, batch_fail = record_batch_results(
                batch_items, files, batch_id, state["articles"], result, failed_names
            )
            save_state(state)

            logger.info(
                "Batch %d/%d done | batch_id=%s | status=%s | "
                "ok=%d | failed=%d | remaining_batches=%d",
                batch_number, total_batches, batch_id, final_batch.get("status"),
                batch_ok, batch_fail, remaining_batches,
            )
        except Exception as exc:
            result["failed"] += len(batch_items)
            for item in batch_items:
                failed_names.append(item["file_name"])
            logger.error(
                "Failed to attach/poll batch %d/%d | remaining_batches=%d | error=%s",
                batch_number, total_batches, remaining_batches, exc,
            )

def get_or_create_store(state: dict) -> str:
    """
    Return the id of the Vector Store to use.

    1. Use the store saved in the state, if it still exists.
    2. If not, use an existing store with the same name and replace its files.
    3. If there is none, create a new store.

    In cases 2 and 3, all articles are uploaded again.
    """
    store_id = state.get("openai_store_id")

    if store_id:
        resp = requests.get(f"{BASE_API}/vector_stores/{store_id}", headers=HEADERS, timeout=20)
        if resp.status_code == 200:
            logger.info("Using existing Vector Store: %s", store_id)
            return store_id
        # 404 means the store was deleted. Any other error is a real problem.
        if resp.status_code != 404:
            resp.raise_for_status()
        logger.warning("Stored Vector Store %s not found.", store_id)

    # The saved upload info belongs to a store we cannot use, so start again
    clear_upload_info(state)

    store_id = find_store_by_name(STORE_DISPLAY_NAME)
    if store_id:
        logger.info("Found Vector Store by name: %s (%s)", store_id, STORE_DISPLAY_NAME)
        mark_store_files_as_old(store_id, state)
    else:
        resp = requests.post(
            f"{BASE_API}/vector_stores",
            headers={**HEADERS, "Content-Type": "application/json"},
            json={"name": STORE_DISPLAY_NAME},
            timeout=20,
        )
        resp.raise_for_status()
        store_id = resp.json()["id"]
        logger.info("Created new Vector Store: %s (%s)", store_id, STORE_DISPLAY_NAME)

    state["openai_store_id"] = store_id
    save_state(state)
    return store_id

def remove_file_from_store(store_id: str, file_id: str) -> None:
    """Remove one file from the Vector Store, so searches no longer return it."""
    resp = requests.delete(
        f"{BASE_API}/vector_stores/{store_id}/files/{file_id}",
        headers=HEADERS,
        timeout=20,
    )
    # 404 means the file is already gone, which is what we want
    if resp.status_code != 404:
        resp.raise_for_status()


def remove_old_versions(store_id: str, state: dict) -> None:
    """
    Remove old article versions from the Vector Store.

    An old version is removed only after the new version is attached, so an
    article is never missing. If a removal fails, the next run tries again.
    """
    for article_id, entry in state["articles"].items():
        old_file_ids = entry.get("openai_old_file_ids")
        if not old_file_ids:
            continue

        # Keep the old version while the new one is not attached yet
        is_pending = bool(entry.get("openai_pending_hash"))
        is_uploaded = entry.get("openai_uploaded_hash") == entry.get("hash")
        if is_pending or not is_uploaded:
            continue

        not_removed = []
        for file_id in old_file_ids:
            try:
                remove_file_from_store(store_id, file_id)
                logger.info("  [REMOVED OLD VERSION] article %s -> %s", article_id, file_id)
            except requests.RequestException as exc:
                not_removed.append(file_id)
                logger.warning(
                    "Could not remove old file %s, will retry next run: %s", file_id, exc
                )

        if not_removed:
            entry["openai_old_file_ids"] = not_removed
        else:
            del entry["openai_old_file_ids"]
        save_state(state)

def run_uploader(state: dict) -> dict:
    """
    Run stage 2: upload changed files and attach them to the Vector Store.

    Returns the number of uploaded, skipped and failed files, and the
    estimated number of chunks.
    """
    result = {"uploaded": 0, "skipped": 0, "failed": 0, "est_chunks": 0}
    failed_names = []
    state.setdefault("articles", {})

    md_files = sorted(OUTPUT_DIR.rglob("*.md"))
    logger.info("STAGE 2: Found %d Markdown files under %s.", len(md_files), OUTPUT_DIR)
    if not md_files:
        logger.warning("No Markdown files found. Skipping upload.")
        return result

    # Step 1: find or create the Vector Store
    store_id = get_or_create_store(state)

    # Step 2: upload new and changed files
    pending_items = upload_changed_files(md_files, state, result, failed_names)
    logger.info(
        "STAGE 2 DONE | store=%s | pending_attach=%d | skipped=%d | failed=%d",
        store_id, len(pending_items), result["skipped"], result["failed"],
    )

    # Step 3: attach the uploaded files to the Vector Store
    attach_all_batches(store_id, pending_items, state, result, failed_names)

    # Step 4: remove old versions of updated articles
    remove_old_versions(store_id, state)

    if failed_names:
        logger.error(
            "FAILED FILES (%d):\n  - %s",
            len(failed_names), "\n  - ".join(failed_names),
        )
    return result

def main() -> int:

    """
    Returns the exit code: 0 if everything worked, 1 if there was an error.
    """

    started_at = get_utc_time()

    state = load_state()
    try:
        scrape_counts = run_scraper(state)
    except requests.RequestException as exc:
        logger.error("Network error while fetching articles: %s", exc)
        return 1
    # Stage 1 is already saved, so the next run can continue from here
    try:
        upload_counts = run_uploader(state)
    except requests.RequestException as exc:
        logger.error("Network error while uploading to OpenAI: %s", exc)
        return 1

    finished_at = get_utc_time()

    # Save the summary in the state file and in its own file
    summary = {
        "started_at": started_at,
        "finished_at": finished_at,
        "scrape": scrape_counts,
        "upload": upload_counts,
        "total_tracked": len(state.get("articles", {})),
    }
    state["last_run"] = finished_at
    state["last_summary"] = summary
    save_state(state)
    save_json_atomic(LAST_RUN_FILE, summary)

    logger.info(
        "FINAL SUMMARY | added=%d updated=%d scrape_skipped=%d | "
        "uploaded=%d upload_skipped=%d failed=%d est_chunks=%d",
        scrape_counts["added"],
        scrape_counts["updated"],
        scrape_counts["skipped"],
        upload_counts["uploaded"],
        upload_counts["skipped"],
        upload_counts["failed"],
        upload_counts["est_chunks"],
    )

    return 0

if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        logger.exception("Unexpected error")
        exit_code = 1
    publish_log()
    sys.exit(exit_code)
