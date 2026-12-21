"""
Regenerate every image in docs/images from the REAL software, fully offline.

    cd tools/screenshots && npm install && cd ../..
    pip install playwright && playwright install chromium
    python tools/screenshots/make_screenshots.py          # or: make screenshots

What is captured (nothing is mocked up):

  demo-contest.png, demo-email.png   the actual output of `python -m scripts.demo`
  api-*.png                          the actual Swagger UI of the actual FastAPI app, driven
                                     by Playwright against `scripts.demo_server` (scripted
                                     model + fixed data; see scripts/standins.py)
  dashboard*.png                     the actual React dashboard (dashboard/), built and driven by
                                     Playwright against the same demo server. The capture asserts
                                     what the UI shows (pending cards, flagged card, counters,
                                     refused confirm) before photographing it, so it doubles as a
                                     smoke test: it refuses to photograph a broken dashboard.
  social-preview.png                 1280x640 card for GitHub's "Social preview" setting,
                                     containing a real excerpt of the demo output

Only presentation is added: a window frame, and CSS that collapses sections of the Swagger UI
(static schema, curl, response headers) so each shot shows request -> response. The sandbox
and CI have no CDN access, so the Swagger bundle comes from npm and is served to the page by
intercepting the CDN URLs FastAPI's /docs asks for.
"""
from __future__ import annotations

import asyncio
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NODE = HERE / "node_modules"
OUT = ROOT / "docs" / "images"
WORK = Path(tempfile.mkdtemp(prefix="shots-"))
PORT = int(os.getenv("SHOT_PORT", "8000"))   # 8000 so the URL shown in the frames is truthful
BASE = f"http://127.0.0.1:{PORT}"
DPR = 2

# ---------------------------------------------------------------------------- palette
INK, INK_BAR, INK_RULE = "#101B26", "#0B141D", "#1B2B3D"
TEXT, DIM, BOLD = "#D5DDE8", "#8799AD", "#F4F7FB"
ANSI = {31: "#F28B82", 32: "#7BD8A4", 33: "#EBC96B", 34: "#7AA8F5", 35: "#C9A0F5", 36: "#69C9E6"}


def font_faces() -> str:
    def face(family: str, weight: int, path: Path) -> str:
        return (f"@font-face{{font-family:'{family}';font-weight:{weight};"
                f"src:url('{path.as_uri()}')}}")

    mono = NODE / "@fontsource/jetbrains-mono/files"
    inter = NODE / "@fontsource/inter/files"
    return "\n".join(
        [face("JetBrains Mono", w, mono / f"jetbrains-mono-latin-{w}-normal.woff2") for w in (400, 500, 700)]
        + [face("Inter", w, inter / f"inter-latin-{w}-normal.woff2") for w in (400, 500, 800)]
    )


# ---------------------------------------------------------------------------- terminal
SGR = re.compile(r"\x1b\[([0-9;]*)m")


def ansi_to_html(text: str) -> str:
    out, pos = [], 0
    st = {"fg": None, "bold": False, "dim": False}

    def open_span() -> str:
        color = st["fg"] or (DIM if st["dim"] else (BOLD if st["bold"] else None))
        css = ([f"color:{color}"] if color else []) + (["font-weight:700"] if st["bold"] else [])
        return f'<span style="{";".join(css)}">' if css else "<span>"

    out.append(open_span())
    for m in SGR.finditer(text):
        out += [html.escape(text[pos:m.start()]), "</span>"]
        pos = m.end()
        for code in (int(c or 0) for c in m.group(1).split(";")):
            if code == 0:
                st.update(fg=None, bold=False, dim=False)
            elif code == 1:
                st["bold"] = True
            elif code == 2:
                st["dim"] = True
            elif code in ANSI:
                st["fg"] = ANSI[code]
        out.append(open_span())
    out += [html.escape(text[pos:]), "</span>"]
    return "".join(out)


def capture_demo() -> str:
    env = dict(os.environ, FORCE_COLOR="1", PYTHONWARNINGS="ignore")
    env.pop("NO_COLOR", None)
    proc = subprocess.run([sys.executable, "-m", "scripts.demo"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    if proc.returncode:
        raise SystemExit(f"demo failed:\n{proc.stderr[-1500:]}")
    return proc.stdout


def terminal_page(body: str, label: str) -> str:
    return f"""<!doctype html><meta charset="utf-8"><style>{font_faces()}
html,body{{margin:0;background:transparent}}
.stage{{padding:26px 30px 44px;display:inline-block}}
.win{{width:770px;background:{INK};border-radius:12px;overflow:hidden;
  box-shadow:0 0 0 1px #22344A,0 18px 40px -12px rgba(8,16,26,.55)}}
.bar{{display:flex;justify-content:space-between;align-items:baseline;padding:13px 22px 12px;background:{INK_BAR};
  border-bottom:1px solid {INK_RULE};font:500 13px 'JetBrains Mono',monospace;color:{DIM}}}
.bar b{{color:{TEXT};font-weight:500}} .bar .p{{color:#7BD8A4}}
pre{{margin:0;padding:18px 22px 24px;font:400 14px/1.6 'JetBrains Mono',monospace;color:{TEXT};white-space:pre;
  font-variant-ligatures:none}}
</style><div class="stage"><div class="win"><div class="bar"><span><span class="p">❯</span> <b>make demo</b></span>
<span>{label}</span></div><pre>{body}</pre></div></div>"""


# ---------------------------------------------------------------------------- swagger
CROP_CSS = """
section.models, .swagger-ui .scheme-container {display:none!important}
.opblock-body > .opblock-description-wrapper, .curl-command, .request-url,
.responses-wrapper > .opblock-section-header, .responses-inner > div > h4,
.responses-inner > table.responses-table, .model-example ul.tab,
tr[data-param-name="x-api-key"] {display:none!important}
.body-param__text {height:92px!important; min-height:0!important}
.highlight-code > .microlight, .live-responses-table pre {max-height:none!important; overflow:visible!important;
   overflow-wrap:break-word!important; white-space:pre-wrap!important}
.live-responses-table, .live-responses-table * {word-break:normal!important}
.copy-to-clipboard, .download-contents, button.reset {display:none!important}
"""
HIDE_HEADERS_JS = """() => document.querySelectorAll('.live-responses-table h5').forEach(h => {
  if (/Response headers/i.test(h.textContent)) { h.style.display='none';
    const n = h.nextElementSibling; if (n) n.style.display='none'; } })"""


async def swagger_assets(route):
    sw = NODE / "swagger-ui-dist"
    url = route.request.url
    if url.endswith("swagger-ui-bundle.js"):
        await route.fulfill(path=str(sw / "swagger-ui-bundle.js"), content_type="application/javascript")
    elif url.endswith("swagger-ui.css"):
        await route.fulfill(path=str(sw / "swagger-ui.css"), content_type="text/css")
    elif "favicon" in url:
        await route.fulfill(path=str(sw / "favicon-32x32.png"), content_type="image/png")
    else:
        await route.abort()


async def run_operation(page, route_text, *, path_param=None, body=None, hide_params=None):
    block = page.locator(".opblock", has_text=route_text).first
    await block.locator(".opblock-summary-control").click()
    await block.locator("button.try-out__btn").click()
    if path_param is not None:
        await block.locator("table.parameters input[type=text]").first.fill(path_param)
    if body is not None:
        await block.locator("textarea.body-param__text").fill(json.dumps(body, indent=2))
    if hide_params == "table":
        await block.locator(".table-container").first.evaluate("e => e.style.display='none'")
    elif hide_params == "all":
        await block.locator(".opblock-body > .opblock-section").first.evaluate("e => e.style.display='none'")
    await block.locator("button.execute").click()
    await block.locator(".live-responses-table .response-col_status").first.wait_for(timeout=15000)
    await page.wait_for_timeout(300)
    await page.evaluate(HIDE_HEADERS_JS)
    return block


def post_json(path: str, body: dict) -> dict:
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def start_demo_server() -> subprocess.Popen:
    db_url = f"sqlite+aiosqlite:///{WORK / f'demo-{time.time_ns()}.db'}"
    env = dict(os.environ, DEMO_DATABASE_URL=db_url, PORT=str(PORT), PYTHONWARNINGS="ignore")
    proc = subprocess.Popen([sys.executable, "-m", "scripts.demo_server"], cwd=ROOT, env=env,
                            stdout=(WORK / "server.log").open("w"), stderr=subprocess.STDOUT)
    for _ in range(80):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1)
            return proc
        except Exception:
            time.sleep(0.25)
    proc.kill()
    raise SystemExit(f"demo server did not start; see {WORK / 'server.log'}")


async def capture_swagger(browser) -> None:
    raw = WORK / "raw"
    raw.mkdir(exist_ok=True)

    # The story, using nothing but the API: a long contest is held for approval; then triage
    # accepts a design-review meeting inside its window; confirming the contest is then refused.
    pid = post_json("/agent/run", {"user_input": "Book the marathon"})["pending_action_id"]

    page = await browser.new_page(viewport={"width": 880, "height": 900}, device_scale_factor=DPR)
    await page.route(re.compile(r"^https?://(?!127\.0\.0\.1)"), swagger_assets)
    await page.goto(f"{BASE}/docs")
    await page.locator(".opblock").first.wait_for()
    await page.add_style_tag(content=CROP_CSS)

    last = await page.locator(".opblock").last.bounding_box()
    await page.screenshot(path=str(raw / "api-overview.png"),
                          clip={"x": 0, "y": 0, "width": 880, "height": last["y"] + last["height"] + 28})

    shots = [
        ("api-email-triage", "/agent/run",
         dict(hide_params="table", body={"user_input": "Check my inbox and handle any meeting requests",
                                         "user_timezone": "Asia/Kolkata"})),
        ("api-pending-review", "/agent/pending", dict(hide_params="all")),
        ("api-confirm-conflict", "/agent/confirm", dict(path_param=pid, body={"decision": "confirm"})),
    ]
    for name, route, kwargs in shots:
        block = await run_operation(page, route, **kwargs)
        await block.scroll_into_view_if_needed()
        await block.screenshot(path=str(raw / f"{name}.png"))
        await block.locator(".opblock-summary-control").click()
    await page.close()


DASH = ROOT / "dashboard"


async def capture_dashboard(browser) -> None:
    """Build the dashboard, drive it against the running demo server, assert, photograph."""
    subprocess.run(["npm", "run", "build"], cwd=DASH, check=True, capture_output=True)
    preview = subprocess.Popen(["npx", "vite", "preview", "--port", "5173", "--strictPort"], cwd=DASH,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:
                urllib.request.urlopen("http://localhost:5173", timeout=1)
                break
            except Exception:
                time.sleep(0.25)
        raw = WORK / "raw"
        raw.mkdir(exist_ok=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 960}, device_scale_factor=DPR)
        await page.route(re.compile(r"^https?://(?!localhost|127\.0\.0\.1)"), lambda r: r.abort())
        await page.goto("http://localhost:5173")
        # The design has a ~2%-opacity film-grain overlay. It is invisible to the eye but makes the
        # PNG ~5x larger, and every regeneration is kept forever in git history: hide it here.
        await page.add_style_tag(content="body::before { display: none !important; }")
        await page.get_by_label("API base URL").fill(f"http://localhost:{PORT}")
        await page.get_by_role("button", name="Connect").click()
        await page.get_by_text("✓ Connected").wait_for(timeout=10_000)

        async def run(text: str) -> None:
            box = page.locator("textarea")
            await box.fill(text)
            await box.press("Enter")
            await page.locator("text=RUNNING").wait_for(state="detached", timeout=20_000)
            await page.wait_for_timeout(500)

        async def tiles() -> dict:
            out = {}
            for t in await page.locator("[class*=statCard]").all_inner_texts():
                val, label = t.split("\n")[:2]
                out[label.strip().lower()] = val.strip()
            return out

        await run("Book the marathon")
        await run("Check my inbox and handle any meeting requests")
        await page.wait_for_timeout(600)

        # What the UI must show, or there is nothing worth photographing.
        assert await page.locator("[class*=_card_]").count() == 3, "expected 3 pending cards"
        assert await page.locator("[class*=cardFlagged]").count() == 1, "expected 1 flagged card"
        chips = await page.locator("[class*=cardFlagged] [class*=signal]").all_inner_texts()
        assert "override_instructions" in chips, chips
        assert (await tiles()).get("awaiting") == "3", await tiles()
        await page.screenshot(path=str(raw / "dashboard.png"))

        marathon = page.locator("[class*=_card_]", has_text="Global Marathon Cup")
        await marathon.get_by_role("button", name="✓ Confirm").click()
        toast = page.get_by_text("Slot is no longer available").last
        await toast.wait_for(timeout=10_000)
        assert "Design review" in await toast.inner_text()
        await page.wait_for_timeout(900)
        assert await page.locator("[class*=_card_]", has_text="Global Marathon Cup").count() == 0
        assert (await tiles()).get("failed") == "1", await tiles()
        await page.screenshot(path=str(raw / "dashboard-conflict.png"))
        await page.close()
    finally:
        preview.terminate()


def browser_frame(img: Path, css_w: int, url: str, pad: int = 20) -> str:
    """``pad`` is page margin around the capture: 20 for docs pages, 0 for a full-bleed app."""
    return f"""<!doctype html><meta charset="utf-8"><style>{font_faces()}
html,body{{margin:0;background:transparent;font-family:Inter,sans-serif}}
.stage{{padding:26px 30px 44px;display:inline-block}}
.win{{width:{css_w}px;border-radius:12px;overflow:hidden;background:#fff;
  box-shadow:0 0 0 1px #CBD3DB,0 18px 40px -12px rgba(8,16,26,.45)}}
.bar{{padding:10px 18px;background:#EEF1F4;border-bottom:1px solid #D6DCE2}}
.pill{{display:inline-block;background:#fff;border:1px solid #D2D9E0;border-radius:999px;padding:5px 16px;
  font:500 13px Inter;color:#3A4655;min-width:260px}} .pill i{{font-style:normal;color:#8A97A6}}
.content{{padding:{pad}px {pad}px {pad + 4 if pad else 0}px;background:#fff}} img{{display:block;width:{css_w - 2 * pad}px}}
</style><div class="stage"><div class="win"><div class="bar"><div class="pill"><i>http://</i>{url}</div></div>
<div class="content"><img src="{img.as_uri()}"></div></div></div>"""


def social_page(excerpt_html: str) -> str:
    return f"""<!doctype html><meta charset="utf-8"><style>{font_faces()}
*{{box-sizing:border-box}} html,body{{margin:0}}
.card{{width:1280px;height:640px;background:#0D1721;color:#E8EEF5;font-family:Inter,sans-serif;position:relative;
  overflow:hidden;padding:58px 72px 0}}
.card::before{{content:"";position:absolute;inset:0;background:radial-gradient(900px 420px at 100% 0%,rgba(123,216,164,.08),transparent 70%)}}
h1{{margin:0;font-weight:800;font-size:76px;letter-spacing:-.022em;line-height:1}}
p.tag{{margin:22px 0 0;font-size:28px;line-height:1.38;color:#9DB0C3;max-width:900px}}
.term{{position:absolute;left:72px;bottom:96px;background:#142230;border-radius:12px;overflow:hidden;
  box-shadow:0 0 0 1px #243A50,0 24px 50px -18px rgba(0,0,0,.6)}}
.term .bar{{padding:11px 22px;background:#0F1B27;border-bottom:1px solid #1F3246;font:500 14px 'JetBrains Mono',monospace;color:{DIM}}}
.term .bar span{{color:#7BD8A4}}
.term pre{{margin:0;padding:18px 24px 20px;font:400 18px/1.62 'JetBrains Mono',monospace;color:{TEXT};white-space:pre;font-variant-ligatures:none}}
.stack{{position:absolute;left:72px;bottom:38px;display:flex;gap:10px;font:500 15px 'JetBrains Mono',monospace;color:#8FA3B8}}
.stack b{{font-weight:500;padding:5px 12px;border:1px solid #27405A;border-radius:6px}}
</style><div class="card"><h1>AI Productivity Agent</h1>
<p class="tag">Contest scheduling and email triage where the model proposes, code validates, and a human approves.</p>
<div class="term"><div class="bar"><span>❯</span> make demo</div><pre>{excerpt_html}</pre></div>
<div class="stack"><b>FastAPI</b><b>LangGraph</b><b>Gemini</b><b>SQLModel</b><b>Alembic</b><b>Docker</b></div></div>"""


async def shoot(browser, html_text: str, selector: str, out: Path, *, omit_background=True, viewport=(1000, 900)):
    page = await browser.new_page(viewport={"width": viewport[0], "height": viewport[1]}, device_scale_factor=DPR)
    f = WORK / f"{out.stem}.html"
    f.write_text(html_text)
    await page.goto(f.as_uri())
    await page.evaluate("document.fonts.ready")
    await page.wait_for_timeout(200)
    await page.locator(selector).screenshot(path=str(out), omit_background=omit_background)
    await page.close()


async def main() -> None:
    if not (NODE / "swagger-ui-dist").exists():
        raise SystemExit("Run `npm install` in tools/screenshots first.")
    OUT.mkdir(parents=True, exist_ok=True)

    ansi = capture_demo()
    lines = ansi.split("\n")
    cut = next(i for i, ln in enumerate(lines) if "3 · Email triage" in ln) - 2
    plain = lambda s: SGR.sub("", s)  # noqa: E731
    excerpt = [ln[4:] for ln in lines if re.match(r"^ {4}mail-\d {2}", plain(ln))]
    assert len(excerpt) == 5, "demo output format changed; update the social-card excerpt"

    from PIL import Image

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        await shoot(browser, terminal_page(ansi_to_html("\n".join(lines[:cut]).strip("\n")), "scenes 1 and 2 of 4"),
                    ".stage", OUT / "demo-contest.png", viewport=(900, 800))
        await shoot(browser, terminal_page(ansi_to_html("\n".join(lines[cut:]).strip("\n")), "scenes 3 and 4 of 4"),
                    ".stage", OUT / "demo-email.png", viewport=(900, 800))

        for flow in (capture_swagger, capture_dashboard):   # each flow gets a fresh server and database
            server = start_demo_server()
            try:
                await flow(browser)
            finally:
                server.terminate()
                server.wait(timeout=10)

        frames = [(n, f"127.0.0.1:{PORT}/docs", 20) for n in
                  ("api-overview", "api-email-triage", "api-pending-review", "api-confirm-conflict")]
        frames += [(n, "localhost:5173", 0) for n in ("dashboard", "dashboard-conflict")]
        for name, url, pad in frames:
            raw = WORK / "raw" / f"{name}.png"
            css_w = Image.open(raw).size[0] // DPR
            await shoot(browser, browser_frame(raw, css_w, url, pad), ".stage", OUT / f"{name}.png",
                        viewport=(1400, 900))

        await shoot(browser, social_page(ansi_to_html("\n".join(excerpt))), ".card",
                    OUT / "social-preview.png", omit_background=False, viewport=(1280, 640))
        await browser.close()

    for png in sorted(OUT.glob("*.png")):
        print(f"  {png.relative_to(ROOT)}  {png.stat().st_size // 1024} KB")


if __name__ == "__main__":
    asyncio.run(main())
