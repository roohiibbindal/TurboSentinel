"""Screenshot evidence that the stack runs under Docker Compose.

Runs real commands against the live stack (`docker compose ps`, `curl /health`,
`curl /api/v1/fleet/summary`), renders their verbatim output in a terminal-style
page, and captures it together with the dashboard served by the frontend container.

    docker compose up -d --build
    python scripts/capture_docker_evidence.py [--chrome PATH]
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots"


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.rstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    blocks = [
        ("docker compose ps -a", run(["docker", "compose", "ps", "-a", "--format",
                                      "table {{.Service}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"])),
        ("curl -s http://localhost:8000/health",
         json.dumps(requests.get("http://localhost:8000/health", timeout=10).json(), indent=2)),
        ("curl -s http://localhost:8000/api/v1/fleet/summary   # aggregated in PostgreSQL",
         json.dumps(requests.get("http://localhost:8000/api/v1/fleet/summary", timeout=10).json()[:4], indent=1)),
        ("docker compose logs bootstrap --no-log-prefix | tail -3",
         "\n".join(run(["docker", "compose", "logs", "bootstrap", "--no-log-prefix"]).splitlines()[-3:])),
    ]
    body = "".join(f'<div class="cmd">$ {html.escape(c)}</div><pre>{html.escape(o)}</pre>' for c, o in blocks)
    page_html = f"""<html><head><style>
      body {{ background:#0d1117; color:#c9d1d9; font: 15px 'DejaVu Sans Mono', monospace; margin:0; }}
      .bar {{ background:#161b22; padding:10px 16px; color:#8b949e; border-bottom:1px solid #30363d; }}
      .wrap {{ padding: 14px 22px; }} .cmd {{ color:#7ee787; margin-top:12px; }}
      pre {{ margin:4px 0 0 0; white-space:pre-wrap; }}
    </style></head><body><div class="bar">turbosentinel — docker compose stack · captured {datetime.now():%Y-%m-%d %H:%M:%S}</div>
    <div class="wrap">{body}</div></body></html>"""
    tmp = Path(tempfile.mkdtemp()) / "terminal.html"
    tmp.write_text(page_html, encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=args.chrome, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1.25)
        pg.goto(tmp.as_uri())
        pg.screenshot(path=str(OUT / "15_docker_compose_running.png"), full_page=True)
        for path, name in [("/system", "15b_docker_dashboard_system_health"), ("/history", "15c_docker_prediction_history")]:
            pg.set_viewport_size({"width": 1600, "height": 1000})
            pg.goto("http://localhost:8501" + path)
            pg.wait_for_selector("[data-testid=stAppViewContainer]", timeout=60_000)
            pg.wait_for_timeout(7000)
            pg.screenshot(path=str(OUT / f"{name}.png"))
        b.close()
    print("saved docker evidence screenshots")


if __name__ == "__main__":
    main()
