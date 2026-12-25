# OptiSigns Knowledge Base Sync

Downloads the articles from [support.optisigns.com](https://support.optisigns.com), converts them to clean Markdown, and uploads only the new or changed ones to an OpenAI Vector Store used by an assistant.

## Setup

You need Docker and an OpenAI API key.

```bash
git clone https://github.com/TriTVH/AI_Assistant_Load_Vector_Store.git
cd AI_Assistant_Load_Vector_Store
docker build -t main.py .
```

## Run locally

```bash
docker run --rm -e API_KEY=sk-... main.py
```

The job runs once and exits with code 0. To keep the sync state between runs, so unchanged articles are skipped, add a volume:

```bash
docker run --rm -e API_KEY=sk-... -v opti-data:/app/data main.py
```

Without Docker (Python 3.12): `pip install -r requirements.txt`, set the `API_KEY` environment variable, then run `python main.py`.

## How it works

1. **Scrape:** get all published articles from the Zendesk API, remove navigation and ads, and save each one as `<title>-<article id>.md`.
2. **Detect changes:** compare the SHA-256 hash of each article with `data/sync_state.json`.
3. **Upload:** send new and changed files to the Vector Store by API, then remove the old versions from it.
4. **Log:** print the number of added, updated and skipped articles, uploaded files and estimated chunks.

## Chunking strategy

Static chunks of **512 tokens** with a **64-token overlap** (12.5%).

- Help articles are mostly short steps, so small chunks keep each search result focused on one topic.
- The overlap keeps context when a list of steps is split between two chunks.
- Each file starts with its title, section and article URL, so the assistant can cite its source.

## Daily job

The job runs once per day on Railway as a cron job. A volume mounted at `/app/data` keeps the sync state between runs.

**Logs:** [Daily job logs](https://gist.github.com/TriTVH/970acbdcd77d5f73d18eb5935c3c6f5f) (updated after every run; earlier runs are under "Revisions")

## Sample answer

Question: *"How do I add a YouTube video?"*

![Assistant answering a sample question](docs/assistant-answer.png)
