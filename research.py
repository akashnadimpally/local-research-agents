#!/usr/bin/env python3
"""
Multi-agent web research on top of Ollama + self-hosted SearXNG + headless-Chromium fetcher.

Pipeline:
  1. Planner  (LLM)  : question -> diverse search queries
  2. Searcher (code) : queries -> URLs via SearXNG
  3. Fetcher  (code) : URLs -> readable page text via headless Chromium
  4. Reader   (LLM)  : page text -> concise, question-focused notes
  5. Critic   (LLM)  : are the notes enough? if not, propose follow-up queries (loops back to 2)
  6. Writer   (LLM)  : reasons over all notes -> final cited answer

Usage:
  python research.py "What changed in the EU AI Act timeline this year?"
  python research.py "..." --rounds 2 --queries 4 --out answer.md

Config via env vars (all optional):
  OLLAMA_MODEL (default llama3.1:8b)  PLANNER_MODEL / READER_MODEL / WRITER_MODEL override per agent
  NUM_CTX (8192)  MAX_PAGE_CHARS (10000)
  OLLAMA_URL, SEARXNG_URL, FETCHER_URL
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import zip_longest

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://localhost:8080")
FETCHER_URL = os.getenv("FETCHER_URL", "http://localhost:8000")

MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
PLANNER_MODEL = os.getenv("PLANNER_MODEL", MODEL)
READER_MODEL = os.getenv("READER_MODEL", MODEL)
WRITER_MODEL = os.getenv("WRITER_MODEL", MODEL)

NUM_CTX = int(os.getenv("NUM_CTX", "8192"))
MAX_PAGE_CHARS = int(os.getenv("MAX_PAGE_CHARS", "10000"))
MAX_NOTE_CHARS = 1500


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- LLM helpers
def llm(model: str, system: str, user: str, json_mode: bool = False, temperature: float = 0.2) -> str:
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": temperature, "num_ctx": NUM_CTX},
    }
    if json_mode:
        payload["format"] = "json"
    r = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=900)
    r.raise_for_status()
    text = r.json()["message"]["content"]
    # Reasoning models (deepseek-r1, qwen3, ...) may emit <think> blocks; drop them
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json(text: str, default):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return default


# --------------------------------------------------------------------------- Agents
def plan_queries(question: str, n: int) -> list[str]:
    system = (
        f"You are a research planner. Today is {date.today():%A, %B %d, %Y}. "
        f"Turn the user's research question into {n} diverse, specific web search queries "
        "that together cover different angles (facts, recent news, opposing views, primary sources). "
        'Reply with JSON only: {"queries": ["...", "..."]}'
    )
    out = parse_json(llm(PLANNER_MODEL, system, question, json_mode=True), {})
    queries = [q for q in out.get("queries", []) if isinstance(q, str) and q.strip()]
    return queries[:n] or [question]


def web_search(query: str, n: int) -> list[dict]:
    try:
        r = httpx.get(
            f"{SEARXNG_URL}/search",
            params={"q": query, "format": "json"},
            timeout=30,
        )
        r.raise_for_status()
        return [
            {"url": x["url"], "title": x.get("title", ""), "snippet": x.get("content", "")}
            for x in r.json().get("results", [])[:n]
        ]
    except httpx.HTTPStatusError as e:
        hint = " (is 'json' listed under search.formats in searxng-settings.yml?)" if e.response.status_code == 403 else ""
        log(f"  ! search failed for '{query}': HTTP {e.response.status_code}{hint}")
    except Exception as e:
        log(f"  ! search failed for '{query}': {e}")
    return []


def fetch_page(url: str) -> dict | None:
    try:
        r = httpx.post(
            f"{FETCHER_URL}/fetch",
            json={"url": url, "max_chars": MAX_PAGE_CHARS},
            timeout=60,
        )
        r.raise_for_status()
        page = r.json()
        return page if len(page.get("text", "")) > 200 else None
    except Exception as e:
        log(f"  ! fetch failed {url}: {str(e)[:120]}")
        return None


def read_note(question: str, page: dict) -> str | None:
    system = (
        "You are a research reader. Extract ONLY the facts from the page that help answer the question: "
        "key claims, numbers, dates, names, and the page's own caveats. Be concise (max ~180 words, bullets ok). "
        "Do not add outside knowledge. If the page contains nothing relevant, reply exactly: NOT_RELEVANT"
    )
    user = (
        f"Question: {question}\n\nPage title: {page.get('title', '')}\nURL: {page['url']}\n\n"
        f"Page content:\n{page['text'][:MAX_PAGE_CHARS]}"
    )
    note = llm(READER_MODEL, system, user)
    if not note or "NOT_RELEVANT" in note[:40]:
        return None
    return note[:MAX_NOTE_CHARS]


def critique(question: str, notes: list[dict], n: int) -> tuple[bool, list[str]]:
    system = (
        f"You are a research critic. Today is {date.today():%B %d, %Y}. Given the question and the notes gathered so far, "
        "decide whether they are sufficient for a well-supported answer. If not, say what is missing and propose "
        f"up to {n} NEW search queries that target the gaps (do not repeat earlier angles). "
        'Reply with JSON only: {"sufficient": true|false, "gaps": "...", "queries": ["..."]}'
    )
    digest = "\n".join(f"[{x['id']}] {x['note'][:400]}" for x in notes) or "(no notes yet)"
    out = parse_json(
        llm(PLANNER_MODEL, system, f"Question: {question}\n\nNotes so far:\n{digest}", json_mode=True), {}
    )
    queries = [q for q in out.get("queries", []) if isinstance(q, str) and q.strip()][:n]
    sufficient = bool(out.get("sufficient", False)) or not queries
    if not sufficient:
        log(f"  critic gaps: {out.get('gaps', '')[:200]}")
    return sufficient, queries


def write_answer(question: str, notes: list[dict]) -> str:
    system = (
        f"You are a careful analyst. Today is {date.today():%B %d, %Y}. Answer the question using ONLY the numbered notes. "
        "First reason through the evidence: where sources agree, where they conflict, and how reliable each looks. "
        "Then write the final answer in markdown with sections '## Answer' and '## Caveats & open questions'. "
        "Cite sources inline like [1] or [2][4]. If the notes do not cover something, say so plainly. "
        "Never invent facts or sources."
    )
    body = "\n\n".join(f"[{x['id']}] {x['title']} ({x['url']})\n{x['note']}" for x in notes)
    return llm(WRITER_MODEL, system, f"Question: {question}\n\nNotes:\n{body}", temperature=0.3)


# --------------------------------------------------------------------------- Orchestrator
def research(question: str, rounds: int, n_queries: int, per_query: int, max_pages: int) -> str:
    seen: set[str] = set()
    notes: list[dict] = []

    log(f"\n[planner] {PLANNER_MODEL}")
    queries = plan_queries(question, n_queries)

    for rnd in range(rounds + 1):
        log(f"\n=== Round {rnd + 1} ===")
        for q in queries:
            log(f"  query: {q}")

        # Search, then interleave results so each query contributes to the page budget
        results = [web_search(q, per_query) for q in queries]
        urls = []
        for group in zip_longest(*results):
            for item in group:
                if item and item["url"] not in seen:
                    seen.add(item["url"])
                    urls.append(item)
        urls = urls[:max_pages]
        log(f"[fetcher] loading {len(urls)} pages in headless Chromium")

        with ThreadPoolExecutor(max_workers=4) as pool:
            pages = list(pool.map(lambda it: fetch_page(it["url"]), urls))

        for item, page in zip(urls, pages):
            if not page:
                continue
            log(f"[reader] {page.get('title', item['url'])[:70]}")
            note = read_note(question, page)
            if note:
                notes.append(
                    {"id": len(notes) + 1, "url": page["url"], "title": page.get("title") or item["title"], "note": note}
                )

        log(f"  {len(notes)} useful notes so far")
        if rnd < rounds:
            log(f"[critic] {PLANNER_MODEL}")
            sufficient, queries = critique(question, notes, n_queries)
            if sufficient:
                log("  critic: evidence is sufficient")
                break

    if not notes:
        return "No usable sources were found. Check that the Docker services are running (see README)."

    log(f"\n[writer] {WRITER_MODEL} reasoning over {len(notes)} notes")
    answer = write_answer(question, notes)
    sources = "\n".join(f"[{x['id']}] {x['title']} — {x['url']}" for x in notes)
    return f"{answer}\n\n## Sources\n{sources}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-agent web research with local LLMs")
    ap.add_argument("question", nargs="?", help="research question (prompted if omitted)")
    ap.add_argument("--rounds", type=int, default=1, help="extra critic-driven follow-up rounds (default 1)")
    ap.add_argument("--queries", type=int, default=3, help="search queries per round (default 3)")
    ap.add_argument("--results", type=int, default=4, help="results taken per query (default 4)")
    ap.add_argument("--pages", type=int, default=6, help="max pages read per round (default 6)")
    ap.add_argument("--out", help="also save the answer to this markdown file")
    args = ap.parse_args()

    question = args.question or input("Research question: ").strip()
    answer = research(question, args.rounds, args.queries, args.results, args.pages)
    print("\n" + answer)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(f"# {question}\n\n{answer}")
        log(f"saved to {args.out}")


if __name__ == "__main__":
    main()
