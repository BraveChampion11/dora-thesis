#!/usr/bin/env python3
"""Terminal labelling helper for the DORA blind v6 files.

Shows one query at a time. You type a short code and press Enter:

  d        DIRECT      (one clear supported action, all details present)
  m        DECOMPOSE   (two or more distinct actions)
  cm       CONDITIONAL, reason missing_info
  ca       CONDITIONAL, reason ambiguous
  cu       CONDITIONAL, reason unsupported_capability
  cn       CONDITIONAL, reason non_action_or_query
  add ?    to any code (e.g. "d?", "cm?") = mark as unsure (saved in notes)
  b        go back one item      h  show this help      q  save and quit

Progress is saved after every answer. Re-run the same command to resume.
Writes a NEW file (<input>_labelled.csv); never modifies the input.

  python scripts/label_cli.py --in-file evaluation/router_benchmark/in_domain_90_blind_v6.csv
"""
import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

COLS = ["item_id", "query", "label", "reason", "notes"]
REASONS = {"m": "missing_info", "a": "ambiguous", "u": "unsupported_capability", "n": "non_action_or_query"}
HELP = (__doc__ or "").split("Progress is saved")[0].split("Shows one query")[1].strip()


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def load(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        if r.fieldnames != COLS:
            die(f"{path}: expected columns {COLS}, found {r.fieldnames}")
        return [dict(x) for x in r]


def save(path, rows):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def parse(tok):
    t = tok.strip().lower()
    unsure = t.endswith("?")
    t = t.rstrip("?").replace(" ", "")
    if t == "d":
        return "DIRECT", "", unsure
    if t == "m":
        return "DECOMPOSE", "", unsure
    if len(t) == 2 and t[0] == "c" and t[1] in REASONS:
        return "CONDITIONAL", REASONS[t[1]], unsure
    return None


def validate(rows):
    bad = []
    for r in rows:
        if r["label"] not in ("DIRECT", "CONDITIONAL", "DECOMPOSE"):
            bad.append((r["item_id"], "missing/invalid label"))
        elif r["label"] == "CONDITIONAL" and r["reason"] not in REASONS.values():
            bad.append((r["item_id"], "CONDITIONAL needs a reason"))
        elif r["label"] != "CONDITIONAL" and r["reason"]:
            bad.append((r["item_id"], "reason only allowed on CONDITIONAL"))
    return bad


def main():
    ap = argparse.ArgumentParser(description="Terminal labelling helper")
    ap.add_argument("--in-file", required=True)
    ap.add_argument("--out-file", default=None)
    a = ap.parse_args()

    in_path = Path(a.in_file)
    if not in_path.is_file():
        die(f"input not found: {in_path}")
    out_path = Path(a.out_file) if a.out_file else in_path.with_name(in_path.stem + "_labelled.csv")
    if out_path.resolve() == in_path.resolve():
        die("output must differ from input")

    src = load(in_path)
    if len({r["item_id"] for r in src}) != len(src):
        die("duplicate item_id in input")
    if out_path.exists():
        rows = load(out_path)
        if [(r["item_id"], r["query"]) for r in rows] != [(r["item_id"], r["query"]) for r in src]:
            die("existing output does not match input (different items/order); not touching it")
        print(f"Resuming from {out_path}")
    else:
        rows = src
        save(out_path, rows)
        print(f"Writing to {out_path}")

    n = len(rows)
    idx = next((i for i, r in enumerate(rows) if not r["label"]), n)
    print("\n" + HELP + "\n")
    while idx < n:
        r = rows[idx]
        print(f"[{idx + 1}/{n}] {r['query']}")
        try:
            tok = input("> ").strip().lower()
        except EOFError:
            tok = "q"
        if tok == "q":
            print(f"Saved. {sum(1 for x in rows if x['label'])}/{n} labelled. Re-run to resume.")
            return
        if tok == "h":
            print(HELP)
            continue
        if tok == "b":
            idx = max(0, idx - 1)
            continue
        p = parse(tok)
        if p is None:
            print("  not understood; try d, m, cm, ca, cu, cn (add ? if unsure), b, h, q")
            continue
        r["label"], r["reason"], unsure = p
        r["notes"] = "unsure" if unsure else ""
        save(out_path, rows)
        idx += 1

    bad = validate(rows)
    if bad:
        die(f"finished but invalid rows: {bad[:5]}")
    from collections import Counter
    c = Counter(r["label"] for r in rows)
    print(f"\nDone. {n}/{n} labelled -> {out_path}")
    print("Counts:", dict(c), "| unsure:", sum(1 for r in rows if r["notes"] == "unsure"))


if __name__ == "__main__":
    main()
    