"""Tiny 'browser as an API': loads a URL in headless Chromium and returns readable text."""
import asyncio
import os
from contextlib import asynccontextmanager

import trafilatura
from fastapi import FastAPI, HTTPException
from playwright.async_api import TimeoutError as PWTimeout
from playwright.async_api import async_playwright
from pydantic import BaseModel

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MAX_TABS = int(os.getenv("MAX_TABS", "4"))

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pw = await async_playwright().start()
    state["browser"] = await pw.chromium.launch(args=["--no-sandbox"])
    state["sem"] = asyncio.Semaphore(MAX_TABS)
    yield
    await state["browser"].close()
    await pw.stop()


app = FastAPI(lifespan=lifespan)


class FetchReq(BaseModel):
    url: str
    max_chars: int = 15000
    timeout_ms: int = 20000


async def block_heavy(route):
    # Skip images/media/fonts: faster, and we only need text
    if route.request.resource_type in {"image", "media", "font"}:
        await route.abort()
    else:
        await route.continue_()


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/fetch")
async def fetch(req: FetchReq):
    if not req.url.startswith(("http://", "https://")):
        raise HTTPException(400, "url must start with http:// or https://")

    async with state["sem"]:
        ctx = await state["browser"].new_context(
            user_agent=USER_AGENT,
            locale="en-US",
            viewport={"width": 1440, "height": 900},
        )
        try:
            page = await ctx.new_page()
            await page.route("**/*", block_heavy)
            await page.goto(req.url, wait_until="domcontentloaded", timeout=req.timeout_ms)
            try:
                # Give JS-rendered content a moment to settle
                await page.wait_for_load_state("networkidle", timeout=4000)
            except PWTimeout:
                pass
            html = await page.content()
            title = await page.title()
            try:
                body_text = await page.inner_text("body")
            except Exception:
                body_text = ""
            final_url = page.url
        except Exception as e:
            raise HTTPException(502, f"fetch failed: {str(e)[:300]}")
        finally:
            await ctx.close()

    text = await asyncio.to_thread(
        trafilatura.extract,
        html,
        output_format="markdown",
        include_tables=True,
        include_comments=False,
        favor_recall=True,
    )
    text = text or body_text or ""
    return {
        "url": final_url,
        "title": title,
        "text": text[: req.max_chars],
        "truncated": len(text) > req.max_chars,
    }
