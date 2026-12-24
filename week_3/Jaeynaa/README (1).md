# NeuroInk – Pre-Mid-Eval Task: CBraMod EEG Embeddings

## Overview

This submission continues from the Week 2 ZuCo2.0 Natural Reading pipeline
(sentence extraction, control-region removal, word/EEG alignment). It:

1. Loads the **pretrained CBraMod** EEG encoder (via `braindecode`) and runs it
   on all valid sentence-reading EEG samples to obtain baseline embeddings.
2. Re-applies the Week 2 **text-guided masking strategy** (Section 5 of the
   Assignment 2 spec) at CBraMod's required patch size, to produce the
   per-(channel, patch) mask used for fine-tuning.
3. Implements a **PEFT (LoRA) fine-tuning script** for CBraMod, targeting the
   last few transformer encoder layers, trained with a masked-reconstruction
   loss against the frozen pretrained embeddings.
4. Saves both pretrained and fine-tuned embeddings, plus a comparison plot,
   for later documentation of pipeline results.

## Files

| File | Description |
|---|---|
| `cbramod_embeddings.py` | Part A: resamples Week 2 EEG to CBraMod's 200 Hz, builds patches, computes BERT word-attention scores, derives the text-guided mask, and runs the frozen pretrained CBraMod to get embeddings. |
| `cbramod_peft_finetune.py` | Part B: LoRA-wraps CBraMod's last `n_tune_layers` encoder layers and fine-tunes on the masked-reconstruction objective. |
| `cbramod_outputs/cbramod_pretrained_records.pkl` | Pretrained CBraMod embeddings + patch metadata for all valid sentences. |
| `cbramod_outputs/cbramod_finetuned_embeddings.pkl` | Fine-tuned CBraMod embeddings for the same sentences. |
| `cbramod_outputs/embedding_comparison.png` | Pretrained vs. fine-tuned embedding heatmap for one example sentence. |

## Key Design Notes

- **Why resampling is needed:** CBraMod's released checkpoint hard-codes a
  patch length of 200 timepoints (its spectral branch does an FFT of length
  200), and it was pretrained on EEG at 200 Hz, so a patch = 1 second. Week
  2's ZuCo EEG is 500 Hz with 50-sample masking patches, so every sentence is
  resampled 500 → 200 Hz before patching, and word time-bounds are rescaled
  to match.
- **Padding instead of dropping short sentences:** sentences shorter than
  1 second (200 samples @ 200 Hz) are zero-padded up to one full patch rather
  than discarded, so no valid sentence is lost just for being short.
- **Data cleaning:** 18 of the 1384 Week 2 sentences had degenerate
  `(1, 1)`-shaped EEG arrays (effectively empty trials) and are excluded —
  consistent with the original assignment's instruction to drop "trials
  without reliable sentence text, EEG, or timing information." This leaves
  **1366 valid sentences**.
- **Masking math:** identical to Week 2 Section 5 (word attention from frozen
  BERT → patch score → top-40% ranking → 75%/25% channel masking), just
  re-applied at the 200-sample patch size CBraMod requires.
- **Reconstruction target:** fine-tuning uses the *pretrained* model's
  clean-input embeddings as a fixed target (not a moving target recomputed
  through the LoRA model), so the loss doesn't drift as LoRA weights update.
- **PEFT target layers:** CBraMod's self-attention (`self_attn_s`,
  `self_attn_t`) uses a raw `Parameter` for Q/K/V, which plain LoRA cannot
  wrap — only `out_proj` and the two FFN layers (`linear1`, `linear2`) are
  LoRA-adapted, on the last `n_tune_layers` (default 4) of CBraMod's 12
  encoder layers.

## Requirements

```bash
pip install torch transformers scipy numpy peft "braindecode[hub]"
```

Internet access is required to download `bert-base-uncased` and the
`braindecode/cbramod-pretrained` checkpoint from Hugging Face on first run.

## How to Run

Run in the same notebook/session as the Week 2 pipeline, so `aligned_data`
(the per-sentence list produced after Week 2's Task 4: alignment, *before*
Week 2's own patching/masking step) is already in memory.

### Part A — Pretrained embeddings

```python
from transformers import BertTokenizer, BertModel
from cbramod_embeddings import load_pretrained_cbramod, run_pipeline, DEVICE

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained(
    "bert-base-uncased", output_attentions=True, attn_implementation="eager"
).to(DEVICE).eval()
for p in bert_model.parameters():
    p.requires_grad = False

cbramod_model = load_pretrained_cbramod(n_chans=105, n_times=1000)

records = run_pipeline(aligned_data, bert_model, tokenizer, cbramod_model,
                        save_dir="./cbramod_outputs")
```

### Part B — PEFT fine-tuning

```python
import pickle
from cbramod_peft_finetune import (
    build_lora_cbramod, MaskedEEGDataset, train, save_finetuned_embeddings
)

with open("./cbramod_outputs/cbramod_pretrained_records.pkl", "rb") as f:
    records = pickle.load(f)

peft_model, device = build_lora_cbramod(n_tune_layers=4, lora_r=8)
dataset = MaskedEEGDataset(records)

peft_model = train(peft_model, device, dataset, epochs=1)

save_finetuned_embeddings(peft_model, device, records, save_dir="./cbramod_outputs")
```

`train()` accepts `max_steps=N` for a quick smoke test before a full run.

## Results Summary

- **1366 / 1384** Week 2 sentences successfully processed (18 excluded for
  degenerate EEG).
- Pretrained CBraMod embeddings: shape `(n_channels, n_patches, 200)` per
  sentence (channels vary by subject; patches vary by sentence length).
- LoRA fine-tuning: **1.5%** of CBraMod's parameters trainable
  (76,800 / 5,000,800), last 4 encoder layers adapted.
- 1 epoch (1366 steps) on a T4 GPU: training loss dropped from ~0.07 to a
  stable ~0.01–0.03 range, indicating the masked-reconstruction objective is
  being learned.
- Mean absolute difference between pretrained and fine-tuned embeddings on a
  sample sentence: **0.054**, confirming fine-tuning produced a real,
  non-trivial change (not a no-op).

## Known Limitations / Next Steps

- Word attention uses only the last BERT layer and each word's first
  sub-token as its representative vector (not specified in the original
  Section 5 spec, this is a reasonable but explicit assumption).
- Fine-tuning was run for 1 epoch as a working proof-of-concept; the full
  fine-tuning run (more epochs, hyperparameter tuning) is scoped for the
  post-mid-eval deadline per the task brief.
- No quantitative downstream evaluation (e.g. probing tasks) has been run yet
  on the fine-tuned embeddings — this is intended for the post-mid-eval phase
  alongside the pretrained-vs-fine-tuned comparison.
