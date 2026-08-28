<p align='center'>
<!-- TODO: add logo / teaser figure -->
<img src='./assets/logo.png' alt='HAP' width='580px' style="display: none;">
</p>

--------------------------------------------------------------------------------

**HAP: Head-Adaptive Visual Token Pruning via Cross-Modal Alignment**<br>
EMNLP 2026

<p align="left">
  <!-- <a href="https://arxiv.org/abs/XXXX.XXXXX">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white">
  </a> -->
  <a href="https://github.com/XXX/HAP">
    <img src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github&logoColor=white">
  </a>
  <img src="https://img.shields.io/badge/Version-v1.0-4c8eda?style=for-the-badge">
</p>

## 📜 Abstract

Recent Vision-Language Models encode high-resolution images into long visual token sequences, incurring prohibitive prefill costs. To compress them, existing methods score each visual token by averaging text-to-visual attention uniformly across all heads, which assumes every head matches the query. However, our empirical analysis shows that misaligned heads dominate the average, amplifying background tokens and drowning out fine-grained cues.

To address this, we propose **PAQ (Prompt-Grounded Attention Quality)**, a metric quantifying how well each head aligns the prompt with image regions. Built on PAQ, our pruning proceeds in three stages. Given a target FLOPs budget, we first partition the transformer layers into groups and allocate a visual token budget to each. Within each group, we then aggregate per-head attention maps via PAQ-weighted softmax into a group-level matrix. Finally, we score visual tokens by this matrix's magnitude and retain the allocated budget per group. By weighting heads with PAQ, our method scores tokens by true relevance to the prompt rather than diluting it through uniform averaging.

Across 18 benchmarks, our method delivers state-of-the-art trade-offs. Specifically, on LLaVA-1.5-7B (9 tasks), retaining only **5.6%** tokens preserves **99.1%** of the original performance, surpassing the strongest baseline AutoPrune by 4.2 points. Code is available.

## ✒️ Contents

- [Abstract](#-abstract)
- [Contents](#️-contents)
- [Overview](#-overview)
- [Preparation](#-preparation)
- [Usage — LLaVA-1.5-7B](#-usage--llava-15-7b)
- [Usage — Qwen2.5-VL-7B](#-usage--qwen25-vl-7b)
- [Usage — InternVL Series](#-usage--internvl-series)
- [Citation](#-citation)
- [License](#️-license)

## 👀 Overview

HAP introduces **PAQ** (Prompt-Grounded Attention Quality), a mutual-information-based metric that measures how well each attention head aligns the text prompt with visual regions. Heads with high PAQ scores are up-weighted during token scoring, preventing misaligned heads from diluting the relevance signal.

The pruning pipeline operates in three stages:

1. **Layer-group budget allocation** — given a target FLOPs budget, partition transformer layers into groups and allocate a visual token retention budget to each.
2. **PAQ-weighted head aggregation** — within each group, per-head text-to-visual attention maps are aggregated via PAQ-weighted softmax into a single group-level attention matrix.
3. **Group-level token selection** — visual tokens are scored by the aggregated matrix and pruned down to the allocated budget per group.

<p align='center'>
<!-- TODO: add architecture figure -->
<!-- <img src='./assets/archi.png' alt='architecture' width='700px'> -->
</p>

## 👨‍💻 Preparation

This codebase is built on top of **LLaVA-1.5** and supports **Qwen2.5-VL-7B** / **Qwen3-VL** / **InternVL** series through VLMEvalKit.

### 1. Clone and enter HAP

```bash
cd hap
```

### 2. Environment setup

All evaluations (LLaVA, Qwen, InternVL) share a unified environment based on `transformers 4.57` + `flash_attn 2.8.3`. Create and activate it with:

```bash
conda create -n hap python=3.10 -y
conda activate hap
pip install -r requirements.txt
```

### 3. Download evaluation data

- **LLaVA benchmarks**: follow the detailed instructions in [LLaVA-Evaluation](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md) to download data.
- **VLMEvalKit benchmarks**: install via `pip install vlmevalkit` (see [VLMEvalKit](https://github.com/open-compass/VLMEvalKit)) when evaluating Qwen or InternVL series. The evaluation driver will download datasets automatically.

### 4. Configure data paths

Edit environment variables in the respective `run_all.sh` scripts to point to your local data paths:

- LLaVA: `llava/run_all.sh`
- Qwen: `qwen/run_all.sh`

## 🎯 Usage — LLaVA-1.5-7B

Navigate to the LLaVA evaluation directory:

```bash
cd hap/llava
```

### Run all benchmarks with default HAP (64 tokens)

```bash
bash run_all.sh all
```


### Compare baseline vs. HAP

```bash
bash run_both_all.sh
```

This runs every benchmark twice (baseline tagged `orig` + HAP tagged `hap`) and saves paired logs.

## 🎯 Usage — Qwen2.5-VL-7B & Qwen3-VL-8B

Navigate to the Qwen evaluation directory:

```bash
cd hap/qwen
```

### Run the original model (baseline)

```bash
bash run_all.sh baseline
```

### Run with HAP (default paper formula)

```bash
bash run_all.sh hap_default
```

This evaluates with VLMEvalKit.

### Run with custom HAP parameters

```bash
bash run_all.sh hap_custom
```



> ⚠️ **Important**: The Qwen evaluation requires VLMEvalKit. Install it with:
> ```bash
> pip install vlmevalkit
> ```
> HAP integrates as a custom model registered in VLMEvalKit. For custom HAP model registration, edit the model registry in `hap/qwen/model.py` and point it to the modeling files in `hap/qwen/modeling_qwen3_vl_hap.py` or `hap/qwen/modeling_qwen2_5_vl_hap.py`.

## 🎯 Usage — InternVL Series

HAP also supports InternVL series through the same VLMEvalKit interface. The core HAP modeling logic for InternVL is located in:

```
hap/internvl/modeling_qwen2_cleaned.py
```

Follow the Qwen evaluation pattern above: register the HAP-enabled InternVL model in VLMEvalKit, set `HAP_DISABLE=0`, and run.

> ⚠️ **Important**: VLMEvalKit must be installed for InternVL evaluation:
> ```bash
> pip install vlmevalkit
> ```

## 🏗️ Project Structure

```
hap/
├── comparable_with_flash/     # SparseVLM-compatible flash_attn utilities
│   ├── score.py               #   Token scoring (attn_postprocess_topk, etc.)
│   ├── attn_utils.py          #   Attention helper ops
│   ├── modeling_sparse_llama.py  # LlamaDynamicvitFlashAttention2 classes
│   ├── builder.py             #   Flash-attn injection helper
│   └── llama_flash_attn_monkey_patch.py  # Monkey-patch for standard Llama
├── llava/                     # LLaVA-1.5-7B evaluation
│   ├── run_all.sh             #   Unified evaluation driver
│   ├── run_both_all.sh        #   Baseline vs HAP comparison
│   ├── collect_results.py     #   Result aggregation
│   ├── llava/                 #   Modified LLaVA model code
│   │   └── model/language_model/modeling_llama_hap.py  # **HAP core**
│   └── scripts/v1_5/eval/     #   Per-benchmark eval scripts
├── qwen/                      # Qwen2.5-VL-7B evaluation (VLMEvalKit)
│   ├── run_all.sh             #   Evaluation driver
│   ├── model.py               #   VLMEvalKit model registration
│   ├── modeling_qwen2_5_vl_hap.py   # Qwen2.5-VL HAP modeling
│   ├── modeling_qwen3_vl_hap.py     # Qwen3-VL HAP modeling
│   ├── smoke_test.py          #   Quick sanity check
│   └── collect_results.py     #   Result aggregation
├── internvl/                  # InternVL HAP modeling
│   └── modeling_qwen2_cleaned.py
└── README.md                  # This file
```

## 🧪 Core Implementation

The key components of HAP are implemented in:

- **`PAQ_score()`** (`hap/llava/llava/model/language_model/modeling_llama_hap.py:1548`): Computes the Prompt-Grounded Attention Quality for each head via mutual information between text-token and visual-token distributions, normalized by the entropy of the visual distribution.

- **`HAP_head()`** (`modeling_llama_hap.py:1581`): Weighted aggregation of per-head text-to-visual attention maps using PAQ scores with a temperature-controlled softmax (default τ=0.25). Heads with low PAQ are down-weighted, preventing misaligned heads from diluting the relevance signal.

- **`HAP_group()`** (`modeling_llama_hap.py:1598`): Groups attention by text-image boundaries and computes per-layer token scores and PAQ metrics for budget allocation.


## 📚 Citation

If you use HAP in your research, please cite our work:

```bibtex
@misc{sun2026hapheadadaptivevisualtoken,
      title={HAP: Head-Adaptive Visual Token Pruning via Cross-Modal Alignment}, 
      author={Yuanhao Sun and Huawei Ji and Yuan Jin and Cheng Deng and Luoyi Fu and Xinbing Wang},
      year={2026},
      eprint={2608.23921},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.23921}, 
}
```

*(BIB information to be updated)*
