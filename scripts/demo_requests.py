"""Exercise the running API with real NASA test engines (demo workflow + smoke test).

    python scripts/demo_requests.py --n 60

Authenticates with the credentials in .env, scores engines from the official test
fleet (and a few unseen-regime FD002 engines), and prints a summary. Every call is
logged by the API, which populates the Prediction History and live monitoring pages.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
SENSORS = [f"s{i}" for i in range(1, 22)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.getenv("API_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--n", type=int, default=60, help="number of engines to score")
    ap.add_argument("--shift", type=int, default=10, help="how many of them come from FD002 (unseen regimes)")
    args = ap.parse_args()
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    r = requests.post(f"{args.url}/api/v1/auth/token",
                      data={"username": env.get("API_USERNAME", "admin"), "password": env.get("API_PASSWORD", "")},
                      timeout=10)
    if not r.ok:
        sys.exit(f"login failed: {r.status_code} {r.text}")
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

    df = pd.read_parquet(ROOT / "data/interim/cmapss_labelled.parquet")
    test = df[df["split"] == "test"]
    base_ids = test[test["subset"].isin(["FD001", "FD003"])]["engine_id"].drop_duplicates()
    shift_ids = test[test["subset"] == "FD002"]["engine_id"].drop_duplicates()
    ids = list(base_ids.sample(args.n - args.shift, random_state=7)) + list(shift_ids.sample(args.shift, random_state=7))
    rows = []
    for eid in ids:
        g = test[test["engine_id"] == eid].sort_values("cycle")
        payload = {"engine": {"engine_id": eid, "readings": g[["cycle", "op1", "op2", "op3", *SENSORS]]
                              .to_dict(orient="records")}, "explain": True}
        resp = requests.post(f"{args.url}/api/v1/predict", json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        p = resp.json()["prediction"]
        rows.append({"engine": eid, "p": p["failure_probability"], "alert": p["alert"], "band": p["risk_band"],
                     "rul_est": p["rul_estimate"], "rul_true": int(g["rul"].iloc[-1]),
                     "ms": resp.json()["latency_ms"]})
    out = pd.DataFrame(rows)
    print(out.head(10).to_string(index=False))
    print(f"\nscored={len(out)} alerts={int(out['alert'].sum())} "
          f"truly_in_window={(out['rul_true'] <= 30).sum()} median_latency_ms={out['ms'].median():.1f}")
    print(requests.get(f"{args.url}/api/v1/monitoring/predictions", timeout=10).json())


if __name__ == "__main__":
    main()
