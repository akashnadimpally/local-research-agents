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

Config via `config.toml` (or `--config path/to/file.toml`), plus optional env var overrides:
  OLLAMA_MODEL, PLANNER_MODEL / READER_MODEL / CRITIC_MODEL / WRITER_MODEL
  NUM_CTX, MAX_PAGE_CHARS, OLLAMA_URL, SEARXNG_URL, FETCHER_URL
"""
import argparse
import json
import os
import re
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from itertools import zip_longest
from pathlib import Path

import httpx

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.toml")

DEFAULT_CONFIG = {
    "services": {
        "ollama_url": "http://localhost:11434",
        "searxng_url": "http://localhost:8080",
        "fetcher_url": "http://localhost:8000",
    },
    "research": {
        "rounds": 1,
        "queries": 3,
        "results": 4,
        "pages": 6,
        "max_page_chars": 10000,
        "max_note_chars": 1500,
        "fetch_workers": 4,
    },
    "ollama": {
        "model": "llama3.1:8b",
        "timeout": 900,
        "options": {"num_ctx": 8192, "temperature": 0.2},
    },
    "agents": {},
}


DEFAULT_AGENT_NAMES = ("planner", "reader", "critic", "writer")


@dataclass(frozen=True)
class AgentSettings:
    """Resolved model, prompt, and Ollama inference settings for one agent."""

    model: str
    options: dict
    ollama_url: str
    timeout: int
    system_prompt: str | None = None
    keep_alive: str | int | None = None


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved runtime configuration from defaults, config file, and env vars."""

    ollama_url: str
    searxng_url: str
    fetcher_url: str
    ollama_timeout: int
    base_model: str
    base_options: dict
    base_keep_alive: str | int | None
    rounds: int
    queries: int
    results: int
    pages: int
    max_page_chars: int
    max_note_chars: int
    fetch_workers: int
    agents: dict[str, AgentSettings]

    def agent(self, name: str) -> AgentSettings:
        """Return settings for `name`, falling back to global defaults if unconfigured."""
        if name in self.agents:
            return self.agents[name]
        env_model = os.getenv(f"{name.upper()}_MODEL")
        return AgentSettings(
            model=env_model or self.base_model,
            options=dict(self.base_options),
            ollama_url=self.ollama_url,
            timeout=self.ollama_timeout,
            system_prompt=None,
            keep_alive=self.base_keep_alive,
        )


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _resolve_agent(
    name: str,
    agent_cfg: dict,
    presets: dict,
    base_model: str,
    base_options: dict,
    base_url: str,
    base_timeout: int,
    base_keep_alive: str | int | None,
) -> AgentSettings:
    preset_name = agent_cfg.get("preset")
    if preset_name:
        if preset_name not in presets:
            raise ValueError(f"Agent '{name}' references unknown preset '{preset_name}'")
        agent_cfg = _deep_merge(presets[preset_name], agent_cfg)

    env_model = os.getenv(f"{name.upper()}_MODEL")
    model = env_model or agent_cfg.get("model") or base_model
    options = _deep_merge(base_options, agent_cfg.get("options", {}))
    prompt = agent_cfg.get("system_prompt")
    prompt = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
    return AgentSettings(
        model=model,
        options=options,
        ollama_url=agent_cfg.get("ollama_url") or base_url,
        timeout=int(agent_cfg.get("timeout", base_timeout)),
        system_prompt=prompt,
        keep_alive=agent_cfg.get("keep_alive", base_keep_alive),
    )


def load_config(config_path: str | None = None) -> RuntimeConfig:
    """Load TOML config (if present) and apply environment variable overrides."""
    raw = DEFAULT_CONFIG
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if config_path and not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.is_file():
        with path.open("rb") as f:
            raw = _deep_merge(DEFAULT_CONFIG, tomllib.load(f))

    services = raw["services"]
    res = raw["research"]
    ollama = raw["ollama"]
    presets = raw.get("presets", {})
    agents_raw = raw.get("agents", {})

    base_url = os.getenv("OLLAMA_URL") or services["ollama_url"]
    base_timeout = int(ollama.get("timeout", 900))
    base_model = os.getenv("OLLAMA_MODEL") or ollama.get("model", "llama3.1:8b")
    base_options = dict(ollama.get("options", {}))
    if os.getenv("NUM_CTX"):
        base_options["num_ctx"] = int(os.environ["NUM_CTX"])
    base_keep_alive = ollama.get("keep_alive")

    agent_names = dict.fromkeys((*DEFAULT_AGENT_NAMES, *agents_raw.keys()))
    agents = {
        name: _resolve_agent(
            name,
            agents_raw.get(name, {}),
            presets,
            base_model,
            base_options,
            base_url,
            base_timeout,
            base_keep_alive,
        )
        for name in agent_names
    }

    return RuntimeConfig(
        ollama_url=base_url,
        searxng_url=os.getenv("SEARXNG_URL") or services["searxng_url"],
        fetcher_url=os.getenv("FETCHER_URL") or services["fetcher_url"],
        ollama_timeout=base_timeout,
        base_model=base_model,
        base_options=base_options,
        base_keep_alive=base_keep_alive,
        rounds=int(res["rounds"]),
        queries=int(res["queries"]),
        results=int(res["results"]),
        pages=int(res["pages"]),
        max_page_chars=int(os.getenv("MAX_PAGE_CHARS") or res["max_page_chars"]),
        max_note_chars=int(res["max_note_chars"]),
        fetch_workers=int(res["fetch_workers"]),
        agents=agents,
    )


def render_prompt(template: str | None, default: str, **vars: object) -> str:
    """Apply safe placeholder substitution without breaking literal JSON braces."""
    text = template or default
    for k, v in vars.items():
        text = text.replace(f"{{{k}}}", str(v))
    return text


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- LLM helpers
def llm(
    cfg: RuntimeConfig,
    agent_name: str,
    system: str,
    user: str,
    json_mode: bool = False,
) -> str:
    agent = cfg.agent(agent_name)
    payload: dict = {
        "model": agent.model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": agent.options,
    }
    if agent.keep_alive is not None:
        payload["keep_alive"] = agent.keep_alive
    if json_mode:
        payload["format"] = "json"
    r = httpx.post(f"{agent.ollama_url}/api/chat", json=payload, timeout=agent.timeout)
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
def plan_queries(cfg: RuntimeConfig, question: str, n: int) -> list[str]:
    today = f"{date.today():%A, %B %d, %Y}"
    default_system = (
        f"You are a research planner. Today is {today}. "
        f"Turn the user's research question into {n} diverse, specific web search queries "
        "that together cover different angles (facts, recent news, opposing views, primary sources). "
        'Reply with JSON only: {"queries": ["...", "..."]}'
    )
    system = render_prompt(cfg.agents["planner"].system_prompt, default_system, today=today, n=n)
    out = parse_json(llm(cfg, "planner", system, question, json_mode=True), {})
    queries = [q for q in out.get("queries", []) if isinstance(q, str) and q.strip()]
    return queries[:n] or [question]


def web_search(cfg: RuntimeConfig, query: str, n: int) -> list[dict]:
    try:
        r = httpx.get(
            f"{cfg.searxng_url}/search",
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


def fetch_page(cfg: RuntimeConfig, url: str) -> dict | None:
    try:
        r = httpx.post(
            f"{cfg.fetcher_url}/fetch",
            json={"url": url, "max_chars": cfg.max_page_chars},
            timeout=60,
        )
        r.raise_for_status()
        page = r.json()
        return page if len(page.get("text", "")) > 200 else None
    except Exception as e:
        log(f"  ! fetch failed {url}: {str(e)[:120]}")
        return None


def read_note(cfg: RuntimeConfig, question: str, page: dict) -> str | None:
    today = f"{date.today():%B %d, %Y}"
    default_system = (
        "You are a research reader. Extract ONLY the facts from the page that help answer the question: "
        "key claims, numbers, dates, names, and the page's own caveats. Be concise (max ~180 words, bullets ok). "
        "Do not add outside knowledge. If the page contains nothing relevant, reply exactly: NOT_RELEVANT"
    )
    system = render_prompt(cfg.agents["reader"].system_prompt, default_system, today=today)
    user = (
        f"Question: {question}\n\nPage title: {page.get('title', '')}\nURL: {page['url']}\n\n"
        f"Page content:\n{page['text'][:cfg.max_page_chars]}"
    )
    note = llm(cfg, "reader", system, user)
    if not note or "NOT_RELEVANT" in note[:40]:
        return None
    return note[:cfg.max_note_chars]


def critique(cfg: RuntimeConfig, question: str, notes: list[dict], n: int) -> tuple[bool, list[str]]:
    today = f"{date.today():%B %d, %Y}"
    default_system = (
        f"You are a research critic. Today is {today}. Given the question and the notes gathered so far, "
        "decide whether they are sufficient for a well-supported answer. If not, say what is missing and propose "
        f"up to {n} NEW search queries that target the gaps (do not repeat earlier angles). "
        'Reply with JSON only: {"sufficient": true|false, "gaps": "...", "queries": ["..."]}'
    )
    system = render_prompt(cfg.agents["critic"].system_prompt, default_system, today=today, n=n)
    digest = "\n".join(f"[{x['id']}] {x['note'][:400]}" for x in notes) or "(no notes yet)"
    out = parse_json(
        llm(cfg, "critic", system, f"Question: {question}\n\nNotes so far:\n{digest}", json_mode=True), {}
    )
    queries = [q for q in out.get("queries", []) if isinstance(q, str) and q.strip()][:n]
    sufficient = bool(out.get("sufficient", False)) or not queries
    if not sufficient:
        log(f"  critic gaps: {out.get('gaps', '')[:200]}")
    return sufficient, queries


def write_answer(cfg: RuntimeConfig, question: str, notes: list[dict]) -> str:
    today = f"{date.today():%B %d, %Y}"
    default_system = (
        f"You are a careful analyst. Today is {today}. Answer the question using ONLY the numbered notes. "
        "First reason through the evidence: where sources agree, where they conflict, and how reliable each looks. "
        "Then write the final answer in markdown with sections '## Answer' and '## Caveats & open questions'. "
        "Cite sources inline like [1] or [2][4]. If the notes do not cover something, say so plainly. "
        "Never invent facts or sources."
    )
    system = render_prompt(cfg.agents["writer"].system_prompt, default_system, today=today)
    body = "\n\n".join(f"[{x['id']}] {x['title']} ({x['url']})\n{x['note']}" for x in notes)
    return llm(cfg, "writer", system, f"Question: {question}\n\nNotes:\n{body}")


# --------------------------------------------------------------------------- Orchestrator
def research(
    cfg: RuntimeConfig,
    question: str,
    rounds: int,
    n_queries: int,
    per_query: int,
    max_pages: int,
) -> str:
    seen: set[str] = set()
    notes: list[dict] = []

    log(f"\n[planner] {cfg.agents['planner'].model}")
    queries = plan_queries(cfg, question, n_queries)

    for rnd in range(rounds + 1):
        log(f"\n=== Round {rnd + 1} ===")
        for q in queries:
            log(f"  query: {q}")

        # Search, then interleave results so each query contributes to the page budget
        results = [web_search(cfg, q, per_query) for q in queries]
        urls = []
        for group in zip_longest(*results):
            for item in group:
                if item and item["url"] not in seen:
                    seen.add(item["url"])
                    urls.append(item)
        urls = urls[:max_pages]
        log(f"[fetcher] loading {len(urls)} pages in headless Chromium")

        with ThreadPoolExecutor(max_workers=cfg.fetch_workers) as pool:
            pages = list(pool.map(lambda it: fetch_page(cfg, it["url"]), urls))

        for item, page in zip(urls, pages):
            if not page:
                continue
            log(f"[reader] ({cfg.agents['reader'].model}) {page.get('title', item['url'])[:60]}")
            note = read_note(cfg, question, page)
            if note:
                notes.append(
                    {"id": len(notes) + 1, "url": page["url"], "title": page.get("title") or item["title"], "note": note}
                )

        log(f"  {len(notes)} useful notes so far")
        if rnd < rounds:
            log(f"[critic] {cfg.agents['critic'].model}")
            sufficient, queries = critique(cfg, question, notes, n_queries)
            if sufficient:
                log("  critic: evidence is sufficient")
                break

    if not notes:
        return "No usable sources were found. Check that the Docker services are running (see README)."

    log(f"\n[writer] {cfg.agents['writer'].model} reasoning over {len(notes)} notes")
    answer = write_answer(cfg, question, notes)
    sources = "\n".join(f"[{x['id']}] {x['title']} — {x['url']}" for x in notes)
    return f"{answer}\n\n## Sources\n{sources}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-agent web research with local LLMs")
    ap.add_argument("question", nargs="?", help="research question (prompted if omitted)")
    ap.add_argument("--config", help="path to TOML config file (defaults to config.toml if present)")
    ap.add_argument("--rounds", type=int, default=None, help="extra critic-driven follow-up rounds")
    ap.add_argument("--queries", type=int, default=None, help="search queries per round")
    ap.add_argument("--results", type=int, default=None, help="results taken per query")
    ap.add_argument("--pages", type=int, default=None, help="max pages read per round")
    ap.add_argument("--out", help="also save the answer to this markdown file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    question = args.question or input("Research question: ").strip()
    answer = research(
        cfg,
        question,
        args.rounds if args.rounds is not None else cfg.rounds,
        args.queries if args.queries is not None else cfg.queries,
        args.results if args.results is not None else cfg.results,
        args.pages if args.pages is not None else cfg.pages,
    )
    print("\n" + answer)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(f"# {question}\n\n{answer}")
        log(f"saved to {args.out}")


if __name__ == "__main__":
    main()
