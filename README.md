# Local multi-agent web research (Ollama + SearXNG + headless Chromium)

## Architecture

```mermaid
flowchart TB
    User(["User / CLI: python research.py"]) --> Planner

    subgraph Host["Host Machine (macOS) - research.py"]
        Planner["Planner (LLM): plan_queries()"]
        Searcher["Searcher: web_search()"]
        FetcherClient["Fetcher Client: fetch_page()"]
        Reader["Reader (LLM): read_note()"]
        Critic["Critic (LLM): critique()"]
        Writer["Writer (LLM): final cited answer"]

        Planner -->|"search queries"| Searcher
        Searcher -->|"URLs"| FetcherClient
        FetcherClient -->|"page text"| Reader
        Reader -->|"notes"| Critic
        Critic -->|"gaps found: follow-up queries"| Searcher
        Critic -->|"notes sufficient"| Writer

        Ollama["Ollama (127.0.0.1:11434) - POST /api/chat"]
        Planner -->|"PLANNER_MODEL"| Ollama
        Reader -->|"READER_MODEL"| Ollama
        Critic -->|"OLLAMA_MODEL"| Ollama
        Writer -->|"WRITER_MODEL"| Ollama
    end

    subgraph Docker["Docker Compose (127.0.0.1)"]
        SearXNG["searxng (127.0.0.1:8080) - GET /search?format=json"]
        FastAPI["fetcher FastAPI (127.0.0.1:8000) - POST /fetch"]
        Playwright["Playwright Headless Chromium (MAX_TABS=4)"]
        Trafilatura["Trafilatura (HTML to Markdown)"]

        FastAPI --> Playwright
        Playwright --> Trafilatura
    end

    Searcher -->|"HTTP GET"| SearXNG
    SearXNG -->|"JSON results"| Searcher
    FetcherClient -->|"HTTP POST"| FastAPI
    Trafilatura -->|"extracted text"| FetcherClient

    SearXNG -->|"aggregated search"| SearchEngines(["Public Search Engines"])
    Playwright -->|"page load (JS rendered)"| Web(["Target Web Pages"])
    Writer --> Output(["answer.md / stdout"])
```

Docker runs the two web pieces; the agent script runs on your Mac and talks to Ollama directly.

## Setup

1. Start the web stack (Docker Desktop must be running):
   ```bash
   sed -i '' "s/REPLACE_ME_WITH_openssl_rand_hex_32/$(openssl rand -hex 32)/" searxng-settings.yml
   docker compose up -d --build
   ```
2. Check it works:
   ```bash
   curl -s "http://localhost:8080/search?q=ollama&format=json" | head -c 300
   curl -s -X POST localhost:8000/fetch -H 'content-type: application/json' \
        -d '{"url":"https://example.com"}'
   ```
3. Pull models and install the one dependency:
   ```bash
   ollama pull llama3.1:8b          # or any model you already have
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Run:
   ```bash
   python research.py "Your research question" --rounds 1 --out answer.md
   ```

## Tuning & Custom Agents (`config.toml`)

Edit [config.toml](file:///Users/akashnadimpally/Desktop/Beta/web-research/config.toml) (or pass `--config path/to/file.toml`) to configure and fine-tune any agent (`planner`, `reader`, `critic`, `writer`, or any custom `[agents.<name>]` you add):

- **`preset`**: Optional reusable profile from `[presets.<name>]` so multiple agents can share a model/options baseline.
- **`model`**: Choose any local Ollama model per agent (e.g., a fast model for `reader`, a reasoning model like `qwen3` or `deepseek-r1` for `writer`).
- **`options`**: Pass any Ollama `/api/chat` generation parameters globally under `[ollama.options]` or per agent under `[agents.<name>.options]` (`temperature`, `num_ctx`, `top_p`, `top_k`, `repeat_penalty`, `num_predict`, etc.).
- **`ollama_url` / `timeout` / `keep_alive`**: Optional per-agent overrides (useful if a reasoning model needs a longer timeout or a separate Ollama host).
- **`system_prompt`**: Override any agent's system prompt (supports `{today}` and `{n}` placeholders).
- **`[research]` / `[services]`**: Set default `rounds`, `queries`, `results`, `pages`, `max_page_chars`, `fetch_workers`, and service URLs.

Environment variables still override `config.toml` when set:

| Env var | Purpose |
|---|---|
| `OLLAMA_MODEL` | model for all agents (default `llama3.1:8b`) |
| `PLANNER_MODEL`, `READER_MODEL`, `CRITIC_MODEL`, `WRITER_MODEL` | per-agent model override |
| `NUM_CTX` | context window sent to Ollama (default 8192). Raise it if your RAM allows |
| `MAX_PAGE_CHARS` | text per page given to the reader (default 10000) |

Flags: `--config`, `--rounds` (critic follow-up loops), `--queries`, `--results`, `--pages`, `--out`.

## Notes and limits

- Pages are fetched with headless Chromium with a Chrome user agent, so JavaScript-rendered sites work. Some sites still block bots or show captchas; those pages are skipped.
- PDFs are not handled by the fetcher (Chromium downloads them instead). Add a PDF branch with `pypdf` if you need it.
- SearXNG forwards your queries to public search engines. Engines occasionally rate-limit; the Planner's multiple queries make this rarely matter.
- Ollama queues requests by default. To let reader calls overlap, start Ollama with `OLLAMA_NUM_PARALLEL=2` (uses more RAM).
- Services bind to `127.0.0.1` only, so nothing is exposed to your network.
- Stop everything with `docker compose down`.