#!/usr/bin/env python
"""Aggregate the 6 benchmark scores from the run_all.sh log files / outputs.

Each scorer writes a human-readable metric line to stdout (captured in
logs/<bench>.log) or a result file; this script parses them and prints a
summary table (the same shape as the paper's table).

Usage:
    python collect_results.py [--tag hap] [--logdir logs] [--resultsdir results]
"""
import argparse
import csv
import glob
import json
import os
import re


def last_regex(path, pattern):
    m = None
    if not os.path.exists(path):
        return None
    for line in open(path):
        _m = re.search(pattern, line)
        if _m:
            m = _m
    return m


def parse_sqa(log):
    # the paper reports the image-based accuracy (matches LLaVA-1.5 official)
    m = last_regex(log, r"IMG-Accuracy: ([0-9.]+)%")
    if not m:
        m = last_regex(log, r"Accuracy: ([0-9.]+)%")
    return float(m.group(1)) if m else None


def parse_gqa(log):
    # eval.py prints "Accuracy: 62.01"
    m = last_regex(log, r"^Accuracy:\s*([0-9.]+)")
    return float(m.group(1)) if m else None


def parse_pope(log):
    # eval_pope.py prints "Accuracy: 0.8621"
    m = last_regex(log, r"^Accuracy:\s*([0-9.]+)")
    return float(m.group(1)) * 100 if m else None


def parse_textvqa(log):
    m = last_regex(log, r"Accuracy:\s*([0-9.]+)%")
    return float(m.group(1)) if m else None


def parse_mme(log):
    totals = [float(x) for x in re.findall(r"total score:\s*([0-9.]+)", open(log).read())]
    return sum(totals) if totals else None


def parse_mmvet(results_dir, tag, num_run):
    # the grader model name (gpt-4 / qwen3.6-27b / ...) varies; match any cap-score csv
    files = glob.glob(os.path.join(results_dir, f"{tag}_*_cap-score-{num_run}runs.csv"))
    if not files:
        files = glob.glob(os.path.join(results_dir, f"{tag}*cap-score*.csv"))
    if not files:
        return None
    with open(files[0]) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    # total column may have trailing spaces
    for row in rows:
        if "total" in row and row["total"].strip():
            return float(row["total"].strip())
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=os.environ.get("TAG", "hap"))
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--resultsdir", default="playground/data/eval/mm-vet/results")
    ap.add_argument("--num-run", type=int, default=1)
    args = ap.parse_args()

    def log(b):
        p = os.path.join(args.logdir, f"{b}_{args.tag}.log")
        if os.path.exists(p):
            return p
        return os.path.join(args.logdir, f"{b}.log")
    scores = {
        "SQA": parse_sqa(log("sqa")),
        "GQA": parse_gqa(log("gqa")),
        "POPE": parse_pope(log("pope")),
        "TextVQA": parse_textvqa(log("textvqa")),
        "MME": parse_mme(log("mme")),
        "MMVet": parse_mmvet(args.resultsdir, args.tag, args.num_run),
    }

    print("\n=== HAP-LLaVA benchmark results (tag=%s) ===" % args.tag)
    for k, v in scores.items():
        print(f"  {k:<9}: {v if v is None else round(v, 2)}")

    out = os.path.join(args.logdir, "..", "results", f"metrics_{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
