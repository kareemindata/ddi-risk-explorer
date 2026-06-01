#!/usr/bin/env python
"""Launch the DDI Risk Explorer product demo (local FastAPI + dashboard).

Run:
    python scripts/run_product_demo.py            # http://127.0.0.1:8077
    python scripts/run_product_demo.py --port 9000
Open the printed URL; try the curated demo cases or enter a drug pair / med list.
Decision-support / pharmacovigilance triage only — not diagnostic, not deployment-ready.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8077)
    args = ap.parse_args()
    import uvicorn
    print(f"DDI Risk Explorer demo -> http://{args.host}:{args.port}  (Ctrl-C to stop)")
    uvicorn.run("src.ddi_risk_explorer.product.app:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
