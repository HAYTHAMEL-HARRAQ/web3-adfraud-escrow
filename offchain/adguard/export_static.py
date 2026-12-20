"""Bake the dashboard and its data into one HTML file (a snapshot of a run).

    python -m adguard.export_static --out ../docs/dashboard_preview.html

Needs the local chain and the oracle state of a finished demo run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from .dashboard import STATIC, create_app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="localhost")
    ap.add_argument("--out", type=Path, default=Path("../docs/dashboard_preview.html"))
    a = ap.parse_args()
    client = TestClient(create_app(a.network))
    state = client.get("/api/state").json()
    data = {"/api/state": state, "/api/graph?limit=250": client.get("/api/graph?limit=250").json()}
    for c in state["claims"]:
        url = f"/api/graph?claim_id={c['claim_id']}"
        data[url] = client.get(url).json()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = (STATIC / "index.html").read_text()
    html = html.replace("<script>\nconst fmtAddr", f"<script>window.__STATIC__ = {blob};</script>\n<script>\nconst fmtAddr", 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html)
    print(f"écrit : {a.out} ({a.out.stat().st_size / 1e6:.1f} Mo, {len(state['claims'])} demandes)")


if __name__ == "__main__":
    main()
