#!/usr/bin/env python
"""Smoke test: load LLaVA-1.5-7B + HAP, run a handful of samples with
HAP off (baseline) and HAP on (64-token alignment), verify outputs + [HAP]
prune logs and that decode does not crash."""
import os
import json
import torch

os.environ.setdefault('HAP_PRUNING', '1')
os.environ.setdefault('PRUNE_MIN_TOKENS', '64')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('MAX_NEW_TOKENS', '16')

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image

MODEL_PATH = os.environ.get('MODEL_PATH', '/data1/hiden-20363/OpenGVLab/LLaVA-v1.5-7B')
REPO = os.path.dirname(os.path.abspath(__file__))
N = int(os.environ.get('SMOKE_N', '3'))

# load a few POPE questions + images
qs = [json.loads(l) for l in open(os.path.join(REPO, 'playground/data/eval/pope/llava_pope_test.jsonl'))][:N]
img_dir = os.environ.get('POPE_IMAGES', '/data1/hiden-20363/playground/data/coco/val/val2014')

print('loading model...', flush=True)
tokenizer, model, image_processor, context_len = load_pretrained_model(MODEL_PATH, None, 'LLaVA-v1.5-7B')
model.eval()
print('model loaded', flush=True)

def run_one(q, hap_on):
    image = Image.open(os.path.join(img_dir, q['image'])).convert('RGB')
    qs_text = DEFAULT_IMAGE_TOKEN + '\n' + q['text']
    conv = conv_templates['vicuna_v1'].copy()
    conv.append_message(conv.roles[0], qs_text)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
    image_tensor = process_images([image], image_processor, model.config).to(dtype=torch.float16, device='cuda')
    with torch.inference_mode():
        out = model.generate(input_ids, images=image_tensor, image_sizes=[image.size],
                             do_sample=False, temperature=0, max_new_tokens=16, use_cache=True)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

for hap_on in (False, True):
    os.environ['HAP_PRUNING'] = '1' if hap_on else '0'
    print(f'\n===== HAP_PRUNING={os.environ["HAP_PRUNING"]} =====', flush=True)
    for q in qs:
        try:
            ans = run_one(q, hap_on)
            print(f"  [{q['question_id']}] {q['text'][:50]} -> {ans}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  FAILED [{q['question_id']}]: {type(e).__name__}: {e}", flush=True)
            raise
print('\nsmoke test done', flush=True)
