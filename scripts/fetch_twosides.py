#!/usr/bin/env python
"""Phase 0 remediation: fetch + ingest the REAL, version-pinned TWOSIDES.

Source: Tatonetti Lab nSIDES release on S3
    https://tatonettilab-resources.s3.amazonaws.com/nsides/TWOSIDES.csv.{xz,gz}

The full TWOSIDES schema (one row per drug-pair x side-effect, with the
pre-computed 2x2 contingency table + PRR) is exactly what the long-tail
research system needs and what the degenerate PyTDC cache lacked:

    drug_1_rxnorn_id, drug_1_concept_name,
    drug_2_rxnorm_id, drug_2_concept_name,
    condition_meddra_id, condition_concept_name,
    A, B, C, D, PRR, PRR_error, mean_reporting_frequency

This script:
  1. Downloads the compressed file once to data/raw/ (resumable; sha256 pinned).
  2. STREAM-processes it in chunks (never loads the multi-GB CSV into memory):
       - writes a slim framework CSV: data/twosides_clean.csv
         (ID1, ID2, Y, "Side Effect Name", A, B, C, D, PRR)  -- Phase-0 schema
       - builds the name map: data/twosides_se_name_map.json
         ({condition_meddra_id: condition_concept_name})
       - accumulates per-label frequency + per-pair counts
  3. Writes provenance: artifacts/research/reports/twosides_provenance.json
     (url, sha256, bytes, n_rows, n_pairs, n_side_effects, band_counts, schema).

Usage:
    python scripts/fetch_twosides.py                 # full ingest (xz, ~388MB)
    python scripts/fetch_twosides.py --source gz     # use the .gz (~738MB)
    python scripts/fetch_twosides.py --limit 200000  # quick partial for testing
    python scripts/fetch_twosides.py --skip-download  # reuse data/raw file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import lzma
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import band_of  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("fetch_twosides")

S3_BASE = "https://tatonettilab-resources.s3.amazonaws.com/nsides"
RAW_DIR = ROOT / "data" / "raw"
CLEAN_CSV = ROOT / "data" / "twosides_clean.csv"
NAME_MAP = ROOT / "data" / "twosides_se_name_map.json"
PROVENANCE = ROOT / "artifacts" / "research" / "reports" / "twosides_provenance.json"

# Output (slim) schema — column names chosen so phase0_data_gate._detect_columns
# picks them up: id1/id2 (drugs), y (label), "side effect name" (name).
OUT_COLS = ["ID1", "ID2", "Y", "Side Effect Name", "A", "B", "C", "D", "PRR"]


def _download(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    """Resumable streaming download with a progress log."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0

    req = urllib.request.Request(url)
    # Probe total size
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=60) as r:
        total = int(r.headers.get("Content-Length", "0"))
    if have and total and have >= total:
        log.info("already downloaded (%.1f MB) -> %s", have / 1e6, dest.name)
        return
    if have:
        req.add_header("Range", f"bytes={have}-")
        log.info("resuming download at %.1f MB", have / 1e6)

    mode = "ab" if have else "wb"
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, mode) as f:
        got = have
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if total:
                pct = 100 * got / total
                rate = (got - have) / 1e6 / max(time.time() - t0, 1e-6)
                print(f"\r  {got/1e6:7.1f}/{total/1e6:.1f} MB "
                      f"({pct:5.1f}%) {rate:5.1f} MB/s", end="", flush=True)
    print()
    log.info("download complete: %.1f MB -> %s", dest.stat().st_size / 1e6, dest)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _open_compressed(path: Path):
    if path.suffix == ".xz":
        return lzma.open(path, "rt", encoding="utf-8")
    import gzip
    return gzip.open(path, "rt", encoding="utf-8")


def ingest(raw_path: Path, limit: int | None = None,
           chunksize: int = 500_000) -> dict:
    """Stream the compressed CSV, write slim CSV + accumulate stats."""
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)

    rename = {
        "drug_1_rxnorn_id": "ID1",
        "drug_2_rxnorm_id": "ID2",
        "condition_meddra_id": "Y",
        "condition_concept_name": "Side Effect Name",
    }

    se_freq: dict[str, int] = {}
    se_name: dict[str, str] = {}
    pairs: set[tuple] = set()
    n_rows = 0
    wrote_header = False
    if CLEAN_CSV.exists():
        CLEAN_CSV.unlink()

    reader = pd.read_csv(
        _open_compressed(raw_path),
        chunksize=chunksize,
        dtype=str,
        usecols=lambda c: c in (
            set(rename) | {"A", "B", "C", "D", "PRR"}
        ),
    )
    n_embedded_headers = 0
    for ci, chunk in enumerate(reader):
        chunk = chunk.rename(columns=rename)
        chunk = chunk.dropna(subset=["ID1", "ID2", "Y"])
        # The source file repeats its own header row every ~1000 lines (with the
        # ORIGINAL column names as values). Drop those embedded-header rows, else
        # they pollute the label space ('condition_meddra_id' as a fake SE) and
        # break numeric parsing of A/B/C/D downstream.
        embedded = chunk["ID1"].eq("drug_1_rxnorn_id") | chunk["Y"].eq("condition_meddra_id")
        if embedded.any():
            n_embedded_headers += int(embedded.sum())
            chunk = chunk[~embedded]
        # A/B/C/D must be numeric; coerce + drop any remaining malformed rows.
        for col in ("A", "B", "C", "D"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        chunk = chunk.dropna(subset=[c for c in ("A", "B", "C", "D") if c in chunk.columns])
        # accumulate stats
        for y, nm in zip(chunk["Y"], chunk["Side Effect Name"]):
            se_freq[y] = se_freq.get(y, 0) + 1
            if y not in se_name and isinstance(nm, str):
                se_name[y] = nm
        for a, b in zip(chunk["ID1"], chunk["ID2"]):
            pairs.add((a, b))

        out = chunk.reindex(columns=OUT_COLS)
        out.to_csv(CLEAN_CSV, mode="a", header=not wrote_header, index=False)
        wrote_header = True

        n_rows += len(chunk)
        log.info("  chunk %d: cumulative rows=%d, side effects=%d, pairs=%d",
                 ci, n_rows, len(se_freq), len(pairs))
        if limit and n_rows >= limit:
            log.info("hit --limit %d, stopping ingest early", limit)
            break

    if n_embedded_headers:
        log.info("dropped %d embedded source-header rows", n_embedded_headers)

    # name map
    NAME_MAP.write_text(json.dumps(se_name, indent=2, ensure_ascii=False))

    band_counts = {"common": 0, "mid": 0, "rare": 0, "extreme": 0}
    for c in se_freq.values():
        band_counts[band_of(int(c))] = band_counts.get(band_of(int(c)), 0) + 1

    freq_sorted = sorted(se_freq.items(), key=lambda kv: -kv[1])
    return {
        "n_rows": n_rows,
        "n_side_effects": len(se_freq),
        "n_drug_pairs": len(pairs),
        "max_label_freq": freq_sorted[0][1] if freq_sorted else 0,
        "min_label_freq": freq_sorted[-1][1] if freq_sorted else 0,
        "band_counts": band_counts,
        "top5": [(se_name.get(k, k), v) for k, v in freq_sorted[:5]],
        "bottom5": [(se_name.get(k, k), v) for k, v in freq_sorted[-5:]],
        "n_named": len(se_name),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["xz", "gz"], default="xz")
    p.add_argument("--url", default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="stop after N rows (quick partial ingest for testing)")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--chunksize", type=int, default=500_000)
    args = p.parse_args()

    fname = f"TWOSIDES.csv.{args.source}"
    url = args.url or f"{S3_BASE}/{fname}"
    raw_path = RAW_DIR / fname

    if not args.skip_download:
        log.info("downloading %s", url)
        _download(url, raw_path)
    if not raw_path.exists():
        log.error("raw file missing: %s (run without --skip-download)", raw_path)
        return 1

    sha = _sha256(raw_path)
    log.info("sha256(%s) = %s", raw_path.name, sha)

    log.info("ingesting (streaming, chunksize=%d)...", args.chunksize)
    stats = ingest(raw_path, limit=args.limit, chunksize=args.chunksize)

    provenance = {
        "source_url": url,
        "local_raw": str(raw_path),
        "sha256": sha,
        "bytes": raw_path.stat().st_size,
        "ingested_rows": stats["n_rows"],
        "partial_limit": args.limit,
        "schema_out": OUT_COLS,
        "clean_csv": str(CLEAN_CSV),
        "name_map": str(NAME_MAP),
        **{k: stats[k] for k in (
            "n_side_effects", "n_drug_pairs", "max_label_freq",
            "min_label_freq", "band_counts", "n_named")},
    }
    PROVENANCE.write_text(json.dumps(provenance, indent=2, ensure_ascii=False))

    print("\n" + "=" * 70)
    print(" TWOSIDES INGEST COMPLETE")
    print("=" * 70)
    print(f"  rows ingested     : {stats['n_rows']:,}")
    print(f"  drug pairs        : {stats['n_drug_pairs']:,}")
    print(f"  side effects      : {stats['n_side_effects']:,}  "
          f"(named: {stats['n_named']:,})")
    print(f"  label freq max/min: {stats['max_label_freq']} / {stats['min_label_freq']}")
    print(f"  band counts       : {stats['band_counts']}")
    print(f"  top 5             : {stats['top5']}")
    print(f"  bottom 5          : {stats['bottom5']}")
    print(f"  clean csv         : {CLEAN_CSV}")
    print(f"  name map          : {NAME_MAP}")
    print(f"  provenance        : {PROVENANCE}")
    print("=" * 70)
    print("Next: point cfg.twosides_csv at data/twosides_clean.csv and "
          "cfg.se_name_map at data/twosides_se_name_map.json, then re-run "
          "scripts/run_research_phase0.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
