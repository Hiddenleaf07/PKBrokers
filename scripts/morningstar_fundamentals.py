"""Collect Morningstar fundamentals on weekends and merge them into daily PKL files.

Modes:
  --collect   Fetch MF, MF_Date, FII, FII_Date, FairValue via PKNSETools.morningstartools
              for NSE symbols and write a compact JSON snapshot.
  --merge     Download (or read local) morningstar_fundamentals.json and merge those 5
              columns into one or more daily PKL files without altering OHLCV data.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import os
import pickle
import sys
import tempfile
import threading
from typing import Any, Optional

import pandas as pd
import requests


DEFAULT_JSON_URL = (
    "https://raw.githubusercontent.com/pkjmesra/PKScreener/"
    "actions-data-download/actions-data-download/morningstar_fundamentals.json"
)
NSE_EQUITY_CSV_URLS = (
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://raw.githubusercontent.com/pkjmesra/PKScreener/"
    "actions-data-download/results/Indices/EQUITY_L.csv",
)
MORNINGSTAR_COLUMNS = ("MF", "MF_Date", "FII", "FII_Date", "FairValue")
OHLCV_LOWER = {"open", "high", "low", "close", "volume", "adj close"}


def _atomic_write_bytes(path: str, payload: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".mstar_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _load_existing_snapshot(path_or_url: Optional[str]) -> dict[str, dict[str, Any]]:
    if not path_or_url:
        return {}
    try:
        if path_or_url.startswith(("http://", "https://")):
            resp = requests.get(path_or_url, timeout=30)
            if resp.status_code != 200 or not resp.text:
                return {}
            payload = resp.json()
        elif os.path.isfile(path_or_url):
            with open(path_or_url, "r", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            return {}
        symbols = payload.get("symbols") if isinstance(payload, dict) else None
        return dict(symbols) if isinstance(symbols, dict) else {}
    except Exception as exc:
        print(f"⚠️ Could not load existing snapshot ({path_or_url}): {exc}", file=sys.stderr)
        return {}


def _fetch_nse_symbols() -> list[str]:
    headers = {"User-Agent": "Mozilla/5.0 (PKBrokers Morningstar collector)"}
    for url in NSE_EQUITY_CSV_URLS:
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code != 200 or "SYMBOL" not in resp.text[:200].upper():
                continue
            reader = csv.DictReader(StringIO(resp.text))
            symbols = []
            seen = set()
            for row in reader:
                sym = (row.get("SYMBOL") or row.get("Symbol") or "").strip().upper()
                if sym and sym not in seen:
                    seen.add(sym)
                    symbols.append(sym)
            if symbols:
                print(f"✅ Loaded {len(symbols)} NSE symbols from {url}")
                return symbols
        except Exception as exc:
            print(f"⚠️ Failed loading symbols from {url}: {exc}", file=sys.stderr)
    return []


def _extract_ownership_summary(stock_obj: Any, raw_rows: Any) -> tuple[Optional[float], Optional[str]]:
    """Summarize Morningstar MF/FII ownership rows into (net_change, latest_date)."""
    if not raw_rows or not isinstance(raw_rows, dict) or not raw_rows.get("rows"):
        return None, None
    try:
        df = stock_obj.mutualFundFIIChangeData(rows=raw_rows, sortKey="date")
        if df is None or df.empty:
            return None, None
        net_change = float(pd.to_numeric(df["changeAmount"], errors="coerce").fillna(0.0).sum())
        latest_date = str(df["date"].dropna().iloc[0]).strip() if not df["date"].dropna().empty else None
        return round(net_change, 4), latest_date
    except Exception:
        return None, None


def _collect_one_symbol(symbol: str) -> tuple[str, Optional[dict[str, Any]], bool]:
    """Return (symbol, record_or_none, had_connection_error)."""
    from PKNSETools.morningstartools.stock import Stock

    record: dict[str, Any] = {}
    had_conn_err = False
    try:
        stk = Stock(symbol, exchange="INDIA")
    except (ConnectionError, requests.RequestException):
        return symbol, None, True
    except Exception:
        return symbol, None, False

    try:
        mf_raw = stk.mutualFundOwnership(top=5)
        mf_val, mf_date = _extract_ownership_summary(stk, mf_raw)
        if mf_val is not None:
            record["MF"] = mf_val
        if mf_date:
            record["MF_Date"] = mf_date
    except (ConnectionError, requests.RequestException):
        had_conn_err = True
    except Exception:
        pass

    try:
        fii_raw = stk.institutionOwnership(top=5)
        fii_val, fii_date = _extract_ownership_summary(stk, fii_raw)
        if fii_val is not None:
            record["FII"] = fii_val
        if fii_date:
            record["FII_Date"] = fii_date
    except (ConnectionError, requests.RequestException):
        had_conn_err = True
    except Exception:
        pass

    try:
        fv_raw = stk.fairValue()
        if isinstance(fv_raw, dict) and fv_raw.get("latestFairValue") is not None:
            fv_num = float(fv_raw["latestFairValue"])
            if fv_num > 0:
                record["FairValue"] = round(fv_num, 2)
    except (ConnectionError, requests.RequestException):
        had_conn_err = True
    except Exception:
        pass

    return symbol, (record or None), had_conn_err


def run_collect(
    output_path: str,
    seed_url: Optional[str],
    workers: int,
    max_symbols: int,
    max_consecutive_errors: int,
) -> int:
    # Seed from previous snapshot so transient misses never erase known data
    symbols_map = _load_existing_snapshot(seed_url)
    initial_count = len(symbols_map)
    if initial_count:
        print(f"ℹ️ Seeded {initial_count} existing symbols from previous snapshot")

    symbols = _fetch_nse_symbols()
    if not symbols:
        print("❌ Could not fetch NSE symbol list; aborting without overwriting.", file=sys.stderr)
        return 1

    if max_symbols > 0:
        symbols = symbols[:max_symbols]
        print(f"ℹ️ Limiting run to first {len(symbols)} symbols (--max-symbols)")

    updated = 0
    consecutive_conn_errors = 0
    stop_event = threading.Event()
    lock = threading.Lock()

    def _worker(sym: str):
        if stop_event.is_set():
            return sym, None, False
        return _collect_one_symbol(sym)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_worker, sym): sym for sym in symbols}
        for idx, future in enumerate(as_completed(futures), 1):
            sym, rec, had_conn_err = future.result()
            with lock:
                if rec:
                    merged_rec = dict(symbols_map.get(sym, {}))
                    merged_rec.update(rec)
                    symbols_map[sym] = merged_rec
                    updated += 1
                    consecutive_conn_errors = 0
                elif had_conn_err:
                    consecutive_conn_errors += 1
                    if consecutive_conn_errors >= max_consecutive_errors:
                        print(
                            f"⚠️ Circuit breaker tripped after {consecutive_conn_errors} "
                            "consecutive Morningstar connection errors; saving partial progress.",
                            file=sys.stderr,
                        )
                        stop_event.set()
            if idx % 100 == 0 or idx == len(symbols):
                print(f"Progress: {idx}/{len(symbols)} checked, {updated} updated")

    if not symbols_map:
        print("⚠️ No Morningstar records collected; skipping write to avoid empty file.")
        return 0

    snapshot = {
        "version": 1,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol_count": len(symbols_map),
        "updated_in_run": updated,
        "symbols": symbols_map,
    }
    _atomic_write_bytes(
        output_path,
        json.dumps(snapshot, indent=2, sort_keys=True).encode("utf-8"),
    )
    print(f"✅ Wrote {output_path} ({len(symbols_map)} total symbols, {updated} refreshed)")
    return 0


def _merge_record_into_entry(entry: Any, record: dict[str, Any]) -> tuple[Any, bool]:
    """Attach Morningstar columns onto either a pd.DataFrame or a split-dict entry."""
    valid_items = {
        k: v for k, v in record.items()
        if k in MORNINGSTAR_COLUMNS and v is not None and k.lower() not in OHLCV_LOWER
    }
    if not valid_items:
        return entry, False

    if isinstance(entry, pd.DataFrame):
        if entry.empty:
            return entry, False
        for col, val in valid_items.items():
            entry[col] = val
        return entry, True

    if isinstance(entry, dict) and {"columns", "data", "index"}.issubset(entry.keys()):
        cols = list(entry["columns"])
        rows = entry["data"]
        if not rows:
            return entry, False
        for col, val in valid_items.items():
            if col in cols:
                col_idx = cols.index(col)
                for row in rows:
                    row[col_idx] = val
            else:
                cols.append(col)
                for row in rows:
                    row.append(val)
        entry["columns"] = cols
        return entry, True

    return entry, False


def run_merge(pkl_paths: list[str], source: str) -> int:
    symbols_map = _load_existing_snapshot(source)
    if not symbols_map:
        print(f"ℹ️ No Morningstar snapshot available from {source}; leaving PKL files untouched.")
        return 0

    print(f"ℹ️ Loaded Morningstar fundamentals for {len(symbols_map)} symbols")

    for pkl_path in pkl_paths:
        if not os.path.isfile(pkl_path):
            print(f"ℹ️ Skipping missing PKL: {pkl_path}")
            continue
        with open(pkl_path, "rb") as f:
            stock_dict = pickle.load(f)
        if not isinstance(stock_dict, dict) or not stock_dict:
            print(f"⚠️ Skipping unexpected PKL structure in {pkl_path}")
            continue

        orig_count = len(stock_dict)
        merged_symbols = 0
        for sym, entry in stock_dict.items():
            rec = symbols_map.get(str(sym).upper())
            if not rec:
                continue
            updated_entry, changed = _merge_record_into_entry(entry, rec)
            if changed:
                stock_dict[sym] = updated_entry
                merged_symbols += 1

        if merged_symbols == 0:
            print(f"ℹ️ No matching symbols to merge into {pkl_path}")
            continue

        # Atomic write + reload verification before replacing original PKL
        parent = os.path.dirname(os.path.abspath(pkl_path)) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".mstar_merge_", suffix=".pkl.tmp", dir=parent)
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(stock_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
            with open(tmp_path, "rb") as f:
                verify = pickle.load(f)
            if not isinstance(verify, dict) or len(verify) != orig_count:
                raise RuntimeError(
                    f"Verification failed for {pkl_path}: expected {orig_count} symbols, "
                    f"got {len(verify) if isinstance(verify, dict) else type(verify)}"
                )
            os.replace(tmp_path, pkl_path)
            print(f"✅ Merged Morningstar columns for {merged_symbols}/{orig_count} symbols into {pkl_path}")
        except Exception as exc:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            print(f"⚠️ Merge aborted safely for {pkl_path} (original untouched): {exc}", file=sys.stderr)
            return 1

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Morningstar weekend collector & daily PKL merger")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect", action="store_true", help="Collect Morningstar fundamentals to JSON")
    group.add_argument("--merge", action="store_true", help="Merge Morningstar JSON into PKL file(s)")

    parser.add_argument("--output", default="morningstar_fundamentals.json", help="Output JSON path (--collect)")
    parser.add_argument("--source", default=DEFAULT_JSON_URL, help="Input JSON path or URL (--merge / --collect seed)")
    parser.add_argument("--pkl", nargs="+", default=[], help="PKL file path(s) to enrich (--merge)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers for --collect")
    parser.add_argument("--max-symbols", type=int, default=0, help="Limit symbols for testing (0 = all)")
    parser.add_argument("--max-consecutive-errors", type=int, default=25, help="Circuit breaker threshold")

    args = parser.parse_args(argv)
    if args.collect:
        return run_collect(
            output_path=args.output,
            seed_url=args.source,
            workers=args.workers,
            max_symbols=args.max_symbols,
            max_consecutive_errors=args.max_consecutive_errors,
        )
    return run_merge(pkl_paths=args.pkl, source=args.source)


if __name__ == "__main__":
    sys.exit(main())