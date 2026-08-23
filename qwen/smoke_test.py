#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Smoke test for the HAP Qwen2.5-VL model inside VLMEvalKit.

Usage (from a VLMEvalKit checkout that has qwen2_vl_hap registered):
    HAP_VERBOSE=1 CUDA_VISIBLE_DEVICES=3 python smoke_test.py --datasets RealWorldQA POPE --n 3

HAP hyper-params come from env (HAP_POSITIONS / HAP_BUDGETS / HAP_ATTN_WEIGHTS /
HAP_HEAD_TEMP / HAP_GROUP / HAP_DISABLE). Set HAP_VERBOSE=1 to print prune ratios.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['RealWorldQA'])
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--vkdir', default=os.environ.get('VK_DIR', '/path/to/VLMEvalKit'))
    ap.add_argument('--work-dir', default=None)
    args = ap.parse_args()

    sys.path.insert(0, args.vkdir)
    os.environ.setdefault('WORLD_SIZE', '1')
    from vlmeval.config import supported_VLM
    from vlmeval.dataset import build_dataset

    print('[smoke] building HAP model ...')
    model = supported_VLM['Qwen2.5-VL-7B-Instruct-HAP']()
    print('[smoke] model ready')

    for ds_name in args.datasets:
        print(f'\n===== {ds_name} =====')
        ds = build_dataset(ds_name)
        model.set_dump_image(ds.dump_image)
        for i in range(min(args.n, len(ds.data))):
            row = ds.data.iloc[i]
            idx = row['index']
            if model.use_custom_prompt(ds_name):
                struct = model.build_prompt(row, dataset=ds_name)
            else:
                struct = ds.build_prompt(row)
            try:
                resp = model.generate(message=struct, dataset=ds_name)
            except Exception as e:
                import traceback; traceback.print_exc()
                resp = f'ERROR: {type(e).__name__}: {e}'
            print(f'[{ds_name} idx={idx}] -> {resp[:120]!r}')
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
