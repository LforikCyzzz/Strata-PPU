#!/usr/bin/env python3
"""Check the published native benchmark records offline, optionally against replay logs."""
import argparse
import csv
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
INPUTS = {
    "short": (97, "f5ddb72d91e7c623fd7f7d1e876ea93a252b8a437eed626b08e2b96da41556ef"),
    "medium": (539, "452c9fbdfc8f455c0079bdf9ad2cc5e713ebd6238d8e21d2580865f37bd5115b"),
    "long": (2089, "abdbfcf9c164465a4467f816a06859ee307ab27ba861d60daaf017c218949fd4"),
}


def key(row):
    return row["cohort"], row["arm"], int(row["repeat"])


def check(logs=None):
    with (ROOT / "validation_inventory.csv").open(encoding="utf-8-sig", newline="") as f:
        inventory = list(csv.DictReader(f))
    names = {r["upstream_test"].strip() for r in inventory}
    verified = sum(r["classification"] == "已验证可用路径" for r in inventory)
    if len(inventory) != 146 or len(names) != 146 or "" in names or verified != 130:
        raise ValueError("Historical test inventory changed or contains duplicate names")
    for row in inventory:
        if row["classification"] == "已验证可用路径":
            if not all(row.get(field, "").strip() for field in ("historical_note", "entry_type", "recheck_command")):
                raise ValueError(f"Missing recheck instructions: {row['upstream_test']}")
    print("Inventory: 146 distinct historical entries, 130 verified paths (not a test rerun).")
    for name, (count, sha) in INPUTS.items():
        data = (ROOT / "tokens" / (name + ".tokens")).read_bytes()
        if len(data.split()) != count or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Invalid input: {name}")
    with (ROOT / "performance_runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "tokens" / "outputs.jsonl").open(encoding="utf8") as f:
        records = [json.loads(line) for line in f]
    outputs = {key(r): r["ids"] for r in records}
    expected = {(arm, i) for arm in ("short-matched", "medium-matched", "long-matched",
                                    "long-chunk-only") for i in range(4)}
    if len(rows) != 16 or len(records) != 16 or {key(r)[1:] for r in rows} != expected:
        raise ValueError("Expected one warm-up and three measurements for each setting")
    long_ids = set()
    for row in rows:
        k = key(row)
        _, arm, repeat = k
        ids = outputs.get(k)
        if not ids or len(ids) != 64 or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError(f"Missing or invalid output: {k}")
        if hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest() != row["output_sha256"]:
            raise ValueError(f"Output digest mismatch: {k}")
        if arm.startswith("long-"):
            long_ids.add(tuple(ids))
        if logs:
            log = (logs / f"{arm}-{repeat}.stdout").read_text(encoding="utf8")
            actual = parse_output(log, str(k))
            for i, (a, b) in enumerate(zip_longest(ids, actual), 1):
                if a != b:
                    raise ValueError(f"{k} token {i}: recorded {a}, replay {b}")
    if len(long_ids) != 1:
        raise ValueError("Long-prompt sequences differ")
    print("Verified 3 inputs, 16 output digests and all 8 long-prompt sequences.")
    if logs:
        print("All 16 replay logs match.")


def parse_output(log, label):
    matches = re.findall(r"^[ \t]*output[ \t]*:[ \t]*([0-9 ,\t]+)$", log, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one output line: {label}")
    ids = list(map(int, matches[0].replace(",", " ").split()))
    if len(ids) != 64:
        raise ValueError(f"{label}: expected 64 output tokens, got {len(ids)}")
    return ids


def check_long_replay(logs):
    reference = parse_output(
        (logs / "long-matched-0.stdout").read_text(encoding="utf8"), "long-matched-0"
    )
    for repeat in range(4):
        for arm in ("long-matched", "long-chunk-only"):
            label = f"{arm}-{repeat}"
            ids = parse_output((logs / f"{label}.stdout").read_text(encoding="utf8"), label)
            for position, (expected, actual) in enumerate(zip(reference, ids), 1):
                if expected != actual:
                    raise ValueError(f"{label} token {position}: first run {expected}, got {actual}")
    print("All eight new long-prompt logs have identical 64-token outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--long-replay", type=Path, help="Compare eight new long-prompt logs with each other")
    args = parser.parse_args()
    try:
        check(args.logs)
        if args.long_replay:
            check_long_replay(args.long_replay)
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error))
