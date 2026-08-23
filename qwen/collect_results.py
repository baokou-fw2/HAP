#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Aggregate VLMEvalKit score JSONs into a paper-style table.

Usage:
    python collect_results.py --root outputs/hap_default
    python collect_results.py --root outputs/baseline outputs/hap_default --names Baseline HAP

It finds `Qwen2.5-VL-7B-Instruct-HAP_<dataset>_score.json` under the newest eval-id
subdir of each root and prints a table with the paper targets.
"""
from __future__ import annotations

import argparse
import json
import os


PAPER = {  # (original, HAP) from the paper table (subset we evaluate)
    'MME': (2305, 2293),
    'POPE': (86.2, 85.9),
    'AI2D_TEST': (81.1, 80.3),
    'RealWorldQA': (68.1, 68.6),
}


def _extract_score(score: dict):
    """Return a representative scalar for a score json."""
    if 'Final Score' in score:
        return score['Final Score']
    for k in ('accuracy', 'Accuracy', 'Acc', 'acc', 'Score', 'score', 'EM', 'F1'):
        if k in score:
            return score[k]
    # fallback: first numeric value that looks like a percentage or score
    for k, v in score.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def find_scores(root: str, model: str, datasets):
    """Return {dataset: score} by scanning the newest eval-id subdir."""
    model_root = os.path.join(root, model)
    if not os.path.isdir(model_root):
        return {}
    subdirs = [d for d in os.listdir(model_root) if os.path.isdir(os.path.join(model_root, d))]
    # newest by name (T<date>_G<hash> sorts lexicographically by date)
    subdirs.sort()
    out = {}
    for sub in subdirs:
        sdir = os.path.join(model_root, sub)
        for ds in datasets:
            fp = os.path.join(sdir, f'{model}_{ds}_score.json')
            if os.path.exists(fp):
                try:
                    out[ds] = _extract_score(json.load(open(fp)))
                except Exception as e:
                    out[ds] = f'ERR:{e}'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', nargs='+', required=True)
    ap.add_argument('--names', nargs='+', default=None)
    ap.add_argument('--model', default='Qwen2.5-VL-7B-Instruct-HAP')
    args = ap.parse_args()

    names = args.names or [os.path.basename(r.rstrip('/')) for r in args.root]
    datasets = list(PAPER.keys())

    print(f'{"Dataset":<18}', end='')
    for n in names:
        print(f'| {n:>12}', end='')
    print(f'| {"Paper Orig":>12} | {"Paper HAP":>12} | {"HAP tol":>10}')

    rows = {}
    for root in args.root:
        rows[os.path.abspath(root)] = find_scores(root, args.model, datasets)

    for ds in datasets:
        print(f'{ds:<18}', end='')
        for root in args.root:
            v = rows[os.path.abspath(root)].get(ds)
            s = '-' if v is None else (f'{v:.1f}' if isinstance(v, float) else str(v))
            print(f'| {s:>12}', end='')
        po, ph = PAPER[ds]
        print(f'| {("-" if po is None else f"{po:.1f}"):>12} | {("-" if ph is None else f"{ph:.1f}"):>12} | {("-" if ph is None else "±1.0"):>10}')

    print('\nNote: MME uses Final Score; others use accuracy. MME tolerance ±25, others ±1.0.')


if __name__ == '__main__':
    main()
