# NeuroInk — Assignment 2: Natural Reading EEG Pipeline

## Overview

This assignment implements a compact Natural Reading EEG pipeline using five preprocessed ZuCo 2.0 subject MATLAB files. The pipeline:

1. Extracts sentence-reading EEG streams from MATLAB subject files
2. Aligns EEG signals with word-level time bounds via fixation submatrix matching
3. Creates overlapping temporal EEG patches
4. Computes text-guided word attention scores using frozen BERT
5. Applies the mathematical masking strategy adapted from the CogReader (fMRI-to-text) paper to EEG temporal patches

The pipeline **does not** perform EEG-to-text generation, relation annotation, or task-specific reading analysis — it is focused purely on representation-learning preparation and masking.

---

## Repository Structure

```
<Name>_A2/
├── README.md                  ← This file
├── code.ipynb                 ← Main implementation notebook
└── assets/
    ├── binary_mask.png        ← Visualization: binary mask heatmap
    ├── eeg_original_vs_masked.png  ← Visualization: original vs. masked EEG
    └── patch_scores.png       ← Visualization: patch attention scores bar chart

Data files (not included — download separately):
Data/
├── Mat/
│   ├── resultsYAC_NR.mat
│   ├── resultsYAK_NR.mat
│   ├── resultsYDG_NR.mat
│   ├── resultsYDR_NR.mat
│   └── resultsYFS_NR.mat
└── CSV/
    ├── nr_1.csv  ...  nr_7.csv
    └── nr_1_control_questions.csv  ...  nr_7_control_questions.csv
```

---



## Installation

```bash
# 1. Clone the repository and enter the submission folder
git clone <repo-url>
cd Week2/<Name>_A2

# 2. (Recommended) Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install numpy pandas torch transformers h5py matplotlib unidecode

# 4. Download ZuCo 2.0 data files from https://osf.io/2urht/
#    Place MATLAB files under  Data/Mat/
#    Place CSV files under     Data/CSV/
```

---

## Run Commands

**Run the full pipeline end-to-end via Jupyter:**

```bash
jupyter notebook code.ipynb
# Run All Cells (Kernel → Restart & Run All)
```

**Or execute as a script:**

```bash
jupyter nbconvert --to script code.ipynb
python code.py
```

### Key hyperparameters (set at the top of the patches section)

| Parameter | Value | Description |
|---|---|---|
| `PATCH_SIZE` | 120 | Samples per temporal EEG patch |
| `OVERLAP` | 60 | Sample overlap between adjacent patches |
| `STRIDE` | 60 | `PATCH_SIZE - OVERLAP` |
| `high_patch_fraction` | 0.40 | Top fraction of patches receiving aggressive masking |
| `high_mask_ratio` | 0.75 | Channel masking ratio for high-attention patches |
| `low_mask_ratio` | 0.25 | Channel masking ratio for low-attention patches |

---

## Implementation Notes

### Task 1 — File Inspection
The MATLAB files are v7.3 HDF5 format and are read with **h5py** (not `scipy.io`). CSV files are read with `pandas`. Structural summaries are provided in the [Inspection Summaries](#inspection-summaries) section below.

### Task 2 — Extract Sentence EEG Streams
The loader iterates over `sentenceData/content` and `sentenceData/rawData` for each subject file. ASCII character arrays are decoded to Unicode strings. Sentences with `NaN` in their EEG data or missing `rawEEG` word fields are skipped. Each valid sentence is stored as:
```
data[subject][sentence_text] = [raw_eeg (C×L), word_eeg dict]
```
The extracted data was cleaned by:
- Skipping any sentence that does not have a valid `rawEEG` field under its `word` struct
- Checking for `NaN` sentinel values in raw EEG that mark non-sentence intervals
- Not loading control-question CSV text as sentence stimuli

### Task 3 — Remove Control Regions
Most probably the rawEEGs does not contain control question region. So this part is skipped.

### Task 4 — Align Text with EEG
Word-to-EEG alignment is done by **submatrix search**: for each word, the first fixation EEG segment is located inside the full sentence EEG matrix using element-wise approximate matching (atol = 1e-4). The onset sample is the column index of the first fixation match; the offset sample is the column index of the last fixation match plus its length.

```python
words[word] = (onset_sample, offset_sample)
```

### Task 5 — Create EEG Patches
`create_eeg_patches(eeg)` slides a window of size `PATCH_SIZE` with stride `STRIDE` over the time axis of a sentence EEG array of shape `(C, L)`. Returns a dict mapping `(start, end)` sample tuples to the corresponding `(C, patch_length)` arrays.

### Task 6 — Compute Patch Attention Scores
`word_attention_score(word_list, model, tokenizer)` runs frozen **bert-base-uncased** over the sentence tokens. For every layer and every attention head, query and key projections are extracted directly from `encoder.layer[i].attention.self`, and the per-word received attention is computed. Scores are averaged across all 12 layers and 12 heads, then normalized to sum to 1. Sub-word tokens are merged back to whole words by averaging.

`patch_attention_score(eeg_patches, word_attn, words)` sums the word scores of all words whose sample interval overlaps a given patch interval.

### Task 7 — Text-Guided Masking
`text_guided_patch_masking(...)` implements Section 5.4 exactly:
- Top `⌈0.40 × P⌉` patches → 75% of channels zeroed (randomly selected per patch)
- Remaining patches → 25% of channels zeroed
- Returns `(ranked_patches, patch_scores, masked_patches, binary_mask)`

---

## Inspection Summaries

### MATLAB Files (all five subjects: YAC, YAK, YDG, YDR, YFS)

| Field path | Type | Shape / Notes |
|---|---|---|
| `sentenceData/content` | HDF5 object refs | Array of refs, each pointing to a 1D ASCII uint16 array (sentence text) |
| `sentenceData/rawData` | HDF5 object refs | Each ref → float64 array, transposed to **(channels × samples)** = **(105 × L)** |
| `sentenceData/word` | HDF5 object refs | Each ref → struct with `content`, `rawEEG` sub-fields |
| `sentenceData/word/content` | HDF5 object refs | Per-word ASCII uint16 text arrays |
| `sentenceData/word/rawEEG` | HDF5 object refs | Per-word list of fixation EEG segments (each **(105 × fixation_samples)**) |
| **EEG channels** | — | **105** channels (Biosemi ActiveTwo, 64 scalp + EOG/misc) |
| **Sampling rate** | — | **500 Hz** (standard for ZuCo/ZuCo 2.0 recordings) |
| **Sentences per subject** | — | ~349–400 valid sentences (varies by subject after NaN filtering) |

Sentences with `rawData[0][0] == NaN` are non-reading intervals (breaks, calibration, question screens) and are automatically excluded. Sentences whose `word` struct lacks a `rawEEG` field are also excluded.

### CSV Files (nr_1.csv … nr_7.csv)

| Column | Description |
|---|---|
| `sentence` (or `content`) | Full sentence text for each natural reading trial |
| `sentence_id` / `sentenceID` | Unique integer identifier per sentence |

Seven paragraph-level CSV files, each covering one text passage. Used to cross-reference sentence identifiers and verify that control-question intervals are not leaked into the training stream.

### Control-Question CSV Files (nr_1_control_questions.csv … nr_7_control_questions.csv)

| Column | Description |
|---|---|
| `question` | Comprehension question text |
| `sentence_id` | ID of the sentence the question refers to |
| `answer` | Correct answer label |

These files are used **only** to identify which sentence trials are paired with comprehension questions, confirming those question-screen EEG intervals are excluded from the training pipeline. Control-question text is never used as sentence stimulus input.

---

## Outputs

| File | Description |
|---|---|
| `data.pkl` | Nested dict: `data[subject][sentence_text] = [raw_eeg, word_eeg_dict]` |
| `masked_eeg.pkl` | Nested dict: `results[subject][sentence_text] = [(ranked_patches, patch_scores, masked_patches, binary_mask)]` |

---

## Visualizations

### 1. Binary Mask Heatmap
Displays the binary mask `B ∈ {0,1}^(C×L)` for an example sentence as a 2D heatmap. Red cells indicate masked positions (`B[c,t] = 1`); white cells are unmasked. The horizontal axis is EEG sample index and the vertical axis is channel index.

![Binary Mask Heatmap](../assets/Binary_mask.png)

### 2. Original vs. Masked EEG Signal
Side-by-side line plots of the first 5 channels of the original (z-score normalized) sentence EEG and the corresponding masked EEG. Masked samples appear as gaps (set to `NaN` for visualization). This confirms that high-attention patches have larger contiguous masked regions than low-attention patches.

![Original vs Masked EEG](../assets/original_and_masked_eeg.png)

### 3. Patch Attention Score Bar Chart
Bar chart of the attention score for every EEG sample position, with bars coloured red for samples belonging to the top-40% (high-attention) patches and blue for the remaining patches. This makes the text-guided masking decision spatially interpretable.

![Patch Scores](../assets/patch_scores.png)

---

## References

1. Hollenstein, N., Troendle, M., Zhang, C., & Langer, N. (2020). *ZuCo 2.0: A Dataset of Physiological Recordings During Natural Reading and Annotation.* LREC 2020. [Paper](https://aclanthology.org/2020.lrec-1.18/) · [Dataset](https://osf.io/2urht/)

2. Lu, W., Nie, D., Xue, P., Cui, Z., Li, P., Zhang, D., & Wen, X. *Brain-Inspired fMRI-to-Text Decoding via Incremental and Wrap-Up Language Modeling.* OpenReview. [Paper](https://openreview.net/forum?id=REIo9ZLSYo) · [Code](https://github.com/WENXUYUN/CogReader)

3. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
