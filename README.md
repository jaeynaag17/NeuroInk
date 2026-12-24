# NeuroInk: EEG-to-Text Decoding

A Brain and Cognitive Science Club (IIT Kanpur) project exploring text decoding from EEG recorded during natural reading (ZuCo 2.0).

## Pipeline
1. Extract sentence EEG and align it with words
2. Mask EEG patches using BERT word-attention scores
3. Pretrain a CBraMod encoder to reconstruct the masked EEG
4. Fine-tune the encoder (LoRA and full)
5. Project EEG embeddings into BART for text decoding

## Structure
| Folder | Contents |
|---|---|
| `notebooks/` | Main workflow, numbered in pipeline order |
| `preprocessing/` | Data loading, masking and embedding scripts |
| `models/` | CBraMod, reconstruction decoder, BART projection |
| `training/` | LoRA fine-tuning utilities |
| `docs/` | Detailed preprocessing notes |
| `assets/` | Figures |

## Setup
    pip install -r requirements.txt

Download ZuCo 2.0 from https://osf.io/2urht/ into `Data/`. Data and model weights are not included.
The notebooks were written for Kaggle, so update the dataset and weight paths before running.

## Masking example
![Original and masked EEG](assets/original_and_masked_eeg.png)

## Team
NeuroInk mentors and mentees, Brain and Cognitive Science Club, IIT Kanpur.
