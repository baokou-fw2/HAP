#!/usr/bin/env python
"""Measure per-sample FLOPs for LLaVA-1.5-7B + HAP.

Hooks each LlamaDecoderLayer to record the real per-layer sequence length
during the prefill forward and the number of auto-regressive decode steps,
then counts attention + MLP (+ lm_head) FLOPs layer-by-layer:

  prefill layer FLOPs  = 8*S*H^2 + 4*S^2*H          (QKV + QK^T + AV + O)
  decode  layer FLOPs  = 4*H^2 + 4*L*H              (1 query token, kv len L)
  MLP     layer FLOPs  = 6*S*H*I                     (gate+up+down)
  lm_head / embed      = 2*S*H*V

Usage:
  HAP_PRUNING=0 python measure_flops.py   # baseline
  HAP_PRUNING=1 python measure_flops.py   # HAP 64-token
"""
import os
import json
import torch

os.environ.setdefault('HAP_PRUNING', '1')
os.environ.setdefault('PRUNE_MIN_TOKENS', '64')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image

MODEL_PATH = os.environ.get('MODEL_PATH', '/data1/hiden-20363/OpenGVLab/LLaVA-v1.5-7B')
REPO = os.path.dirname(os.path.abspath(__file__))
N_SAMPLES = int(os.environ.get('FLOP_SAMPLES', '3'))
MAX_NEW = int(os.environ.get('FLOP_MAX_NEW', '8'))

qs = [json.loads(l) for l in open(os.path.join(REPO, 'playground/data/eval/pope/llava_pope_test.jsonl'))][:N_SAMPLES]
img_dir = os.environ.get('POPE_IMAGES', '/data1/hiden-20363/playground/data/coco/val/val2014')

print('loading model...', flush=True)
tokenizer, model, image_processor, context_len = load_pretrained_model(MODEL_PATH, None, 'LLaVA-v1.5-7B')
model.eval()

cfg = model.config
H, I, V = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
n_layers = cfg.num_hidden_layers
print(f'dims: H={H} I={I} V={V} layers={n_layers}', flush=True)

# CLIP ViT-L/14-336 (24 layers, 1024 hidden, 4096 intermediate, 577 tokens incl. CLS)
# + MLP projector (576 x 1024 -> 576 x 4096). Fixed per image.
_VIT_H, _VIT_I, _VIT_N = 1024, 4096, 577
_VIT_PATCH = 576
VIT_FLOPs = 24 * (8 * _VIT_N * _VIT_H * _VIT_H + 4 * _VIT_N * _VIT_N * _VIT_H + 6 * _VIT_N * _VIT_H * _VIT_I)
VIT_FLOPs += 2 * _VIT_PATCH * _VIT_H * H  # mm projector
print(f'ViT+projector FLOPs = {VIT_FLOPs/1e12:.3f}T (fixed)', flush=True)

# ---- hooks: record input seq len per layer per call ----
per_layer_lens = {i: [] for i in range(n_layers)}   # list of seq len, in call order
orig_fwd = [layer.forward for layer in model.model.layers]

def make_hook(idx, orig):
    def hooked(*a, **kw):
        hs = a[0] if a else kw.get('hidden_states')
        per_layer_lens[idx].append(int(hs.shape[1]))
        return orig(*a, **kw)
    return hooked

for i, layer in enumerate(model.model.layers):
    layer.forward = make_hook(i, orig_fwd[i])

def sample_flops(q):
    image = Image.open(os.path.join(img_dir, q['image'])).convert('RGB')
    conv = conv_templates['vicuna_v1'].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + q['text'])
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, -200, return_tensors='pt').unsqueeze(0).cuda()
    image_tensor = process_images([image], image_processor, model.config).to(dtype=torch.float16, device='cuda')

    for i in range(n_layers):
        per_layer_lens[i] = []
    with torch.inference_mode():
        model.generate(input_ids, images=image_tensor, image_sizes=[image.size],
                       do_sample=False, temperature=0, max_new_tokens=MAX_NEW, use_cache=True)

    # first call of each layer is prefill (seq>1), the rest are decode (seq==1)
    total = 0.0
    for i in range(n_layers):
        lens = per_layer_lens[i]
        if not lens:
            continue
        prefill_len = lens[0]
        n_decode = len(lens) - 1
        total += 8 * prefill_len * H * H + 4 * prefill_len * prefill_len * H   # attn prefill
        total += 6 * prefill_len * H * I                                         # mlp prefill
        for k in range(1, n_decode + 1):
            L = prefill_len + k                                                  # kv len at step k
            total += 4 * H * H + 4 * L * H                                       # attn decode
            total += 6 * 1 * H * I                                               # mlp decode (1 token)
    total += 2 * prefill_len * H * V                                             # lm_head prefill
    total += MAX_NEW * 2 * 1 * H * V                                             # lm_head decode
    total += VIT_FLOPs                                                          # CLIP ViT-L + projector (fixed)
    return total, prefill_len, n_decode

totals = []
for q in qs:
    fl, prefill_len, n_decode = sample_flops(q)
    totals.append(fl)
    print(f"  sample {q['question_id']}: prefill_len={prefill_len} decode={n_decode} "
          f"FLOPs={fl/1e12:.3f}T", flush=True)

avg = sum(totals) / len(totals)
hap_on = os.environ.get('HAP_PRUNING', '1')
print(f"\n[HAP_PRUNING={hap_on}] avg FLOPs/sample = {avg/1e12:.4f}T "
      f"({avg/1e12:.2f}T over {N_SAMPLES} samples)", flush=True)
print(f"[PRUNE_MIN_TOKENS={os.environ.get('PRUNE_MIN_TOKENS','64')}]", flush=True)

with open(os.path.join(REPO, 'results', f'flops_hap{hap_on}.json'), 'w') as f:
    json.dump({'flops': avg, 'T': avg / 1e12, 'hap': hap_on,
               'prefill_len': prefill_len, 'samples': N_SAMPLES, 'max_new': MAX_NEW}, f, indent=2)
