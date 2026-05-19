# SAMBA-ASR-Bangla
This project investigates whether a Mamba-based encoder-decoder ASR system can be trained from scratch on a low-resource language — Bangla — under severe hardware constraints (single Kaggle T4 GPU, 16GB VRAM). 
# Bangla ASR — Mamba-Based Architecture

A Mamba-based Automatic Speech Recognition system for Bangla, trained from scratch on the OpenSLR-53 dataset using a single Kaggle T4 GPU. Inspired by the [Samba-ASR paper](https://arxiv.org/abs/2501.02832) (SandLogic, 2025), this project investigates whether SSM-based ASR can work on a low-resource language under constrained hardware.

**Researcher:** Anisa — HuggingFace: [Anisa206](https://huggingface.co/Anisa206)

---

## Results

| Version | Tokenizer | Test WER | Test CER | Decode |
|---------|-----------|----------|----------|--------|
| V1 (greedy, ep13) | Byte BPE 2k | 130.09% | 83.56% | Greedy |
| V1 (beam=3, ep14) | Byte BPE 2k | 104.81% | 57.44% | Beam=3 |
| V1 (beam=3 + fix, ep14) | Byte BPE 2k | **77.93%** | **47.23%** | Beam=3 + first-token fix |
| V2 | SentencePiece 4k | in progress | in progress | — |

Test set: 11,093 samples from OpenSLR-53 shards 111–121.

---

## Dataset

[OpenSLR-53 Bangla ASR](https://www.openslr.org/53/) — one of the largest publicly available Bangla speech datasets.

| Split | Utterances | Shards |
|-------|-----------|--------|
| Train | ~99,015 | 0–99 |
| Validation | ~10,968 | 100–110 |
| Test | ~11,093 | 111–121 |

- Audio: FLAC, 16kHz, mono
- Actual speech content: ~141 hours (average 4.2s per utterance after silence trimming — 58% of each 10s file was trailing silence)
- Preprocessed mels stored on HuggingFace: [tatakae87/mels-dataset](https://huggingface.co/datasets/tatakae87/mels-dataset)

---

## Architecture

An encoder-decoder model with real Mamba SSM blocks implemented from scratch. The `mamba-ssm` pip package fails to build on Kaggle, so a Python-native parallel scan (O(log T)) replaces the CUDA kernel.

### Encoder — MambaAudioEncoder
```
Input [B, 80, T]
  → ConvFrontend: 2× Conv1d (stride=2) + BatchNorm + GELU  [4× downsample]
  → 4× MambaEncoderBlock: LayerNorm → Bidirectional Mamba + residual
  → LayerNorm
Output [B, T/4, 256]
```

### Decoder — MambaDecoder
```
Input token IDs
  → Embedding + Positional Encoding + Dropout(0.3)
  → 4× CrossMambaBlock:
      Causal Mamba
      → MultiheadAttention cross-attention (8 heads, cross_scale=0.1)
      → FFN (dim×4, GELU, Dropout)
  → LayerNorm → Linear → vocab logits
```

> **Note on Samba-ASR departure:** The original paper uses a pure Mamba cross-connection in the decoder. This project uses `nn.MultiheadAttention` for cross-attention instead. At low-resource scale the attention inductive bias provides more reliable audio-text alignment than learning it implicitly through SSM dynamics.

### Model Config (V1)

| Parameter | Value |
|-----------|-------|
| Hidden dim | 256 |
| Encoder layers | 4 |
| Decoder layers | 4 |
| D_state | 4 |
| D_conv | 4 |
| Vocab size | 2,000 (V1) / 4,000 (V2) |
| Total params | 8.97M |
| Max decode len | 25 (V1) / 40 (V2) |

---

## Tokenizer

### Version 1 — Byte-level BPE (vocab=2000)
Standard HuggingFace BPE tokenizer. Post-training analysis revealed a fundamental mismatch: all Bangla Unicode characters occupy 3 UTF-8 bytes each, so the tokenizer wastes its entire merge budget reconstructing single characters from bytes rather than learning meaningful subword patterns. Average tokenization: **7.58 tokens per word**.

### Version 2 — SentencePiece Unigram (vocab=4000)
Operates on Unicode codepoints natively — the standard choice for Bangla in multilingual NLP (mBERT, IndicBERT, XLM-R). Comparison on 6,850 problem words extracted from V1 test errors:

| Metric | Byte BPE (V1) | SentencePiece (V2) |
|--------|--------------|-------------------|
| Avg tokens/word | 7.58 | 2.41 |
| Words improved | — | 99.9% (6,843/6,850) |
| Avg reduction | — | −5.17 tokens/word |

Example: `বিশ্ববিদ্যালয়` — V1: 14 tokens → V2: 1 token.

---

## Training

### V1 Config

| Setting | Value |
|---------|-------|
| Optimizer | AdamW (cross-attn at 5× LR) |
| Learning rate | 1e-4 → 1e-5 (epoch 12+) |
| Scheduler | CosineAnnealingLR, T_max=20 |
| Batch size | 8 (effective 32 with accumulation) |
| Gradient accumulation | 4 steps |
| Gradient clipping | 1.0 |
| Mixed precision | autocast + GradScaler |
| Dropout | 0.3 |
| EOS weight | 5.0 (fixed) |
| Label smoothing | 0.0 |
| Epochs trained | 16 |

### V2 Changes

| Component | V1 | V2 |
|-----------|----|----|
| Tokenizer | Byte BPE 2k | SentencePiece Unigram 4k |
| EOS weight | 5.0 fixed | Curriculum: 1.0 → 2.0 → 3.0 |
| Data sampling | Uniform shuffle | WeightedRandomSampler (short refs downweighted) |
| Augmentation | None | SpecAugment (freq + time masking) |
| Max decode len | 25 | 40 |
| Total epochs | 20 | 25 |

### Key Training Findings

- **trim_mel** — removing trailing silence from fixed 10s mels was the single largest training improvement: −14% absolute WER in one epoch (151% → 137%)
- **Label smoothing** — smoothing=0.1 was harmful at this scale; removing it recovered ~5 CER points
- **EOS weight** — necessary to prevent premature sequence termination
- **Val WER plateau** — val WER stuck at ~130% from epoch 13 while train loss continued falling, confirming the data capacity ceiling at ~141 hours

---

## Training History (V1)

| Epoch | Train Loss | Val WER | Val CER | Note |
|-------|-----------|---------|---------|------|
| 1 | 3.54 | 268% | — | First Bangla output |
| 6 | 1.74 | 151% | 155% | Stable baseline |
| 7* | 0.54 | 152% | 106% | Reset: EOS=2.0, no label smooth, dropout=0.3 |
| 11 | 0.41 | 137% | 91% | trim_mel applied |
| 12 | 0.27 | 132% | 85% | LR → 1e-5, EOS → 5.0 |
| 13 | 0.25 | 130% | 84% | Best greedy val |
| 14 | 0.24 | 131% | 84% | Best beam=3 test |
| 16 | 0.23 | 130% | 86% | Plateau — stopped |

\* Epoch 7 reset: rewound to epoch 6, retrained with corrected hyperparameters.

---

## Decoding

### Beam Search
```python
beam_size      = 3
length_penalty = 0.6
max_len        = 15  # V1) / 40 (V2)
```
beam=3 outperformed beam=5 (104.81% vs 109%) — the model's probability distributions are well-calibrated enough that wider beam over-explores.

### First-Token Post-Processing Fix
A systematic artifact was identified: a leading garbage token (Bangla dependent vowel sign or 1–2 char fragment) appearing before the real transcription content. This is a decoder initialization issue — diagnostic testing confirmed 0 frames of leading silence in all mel files.

Fix: strip the leading fragment if (1) it starts with a Bangla dependent vowel (মাত্রা), or (2) the first word is ≤2 chars and the rest is >3× longer.

**Impact: −26.88% absolute WER reduction (104.81% → 77.93%) with zero model changes.**

---

## Error Analysis (V1 Final)

Breakdown of 11,092 test samples:

| Error Type | Count | % | Description |
|-----------|-------|---|-------------|
| Near-miss phonetic | 4,470 | 40.3% | Acoustically close but wrong at word level |
| Truncation | 1,142 | 10.3% | max_len=15 ceiling hit |
| Total hallucination | 1,021 | 9.2% | Decoder lost audio signal entirely |
| Word boundary / morphology | 841 | 7.6% | BPE splitting compound words |
| Suffix hallucination | 390 | 3.5% | Decoder didn't stop cleanly |
| Perfect (WER=0%) | 296 | 2.7% | Exact match |

Performance by reference length:

| Ref length | Mean WER | Note |
|-----------|----------|------|
| 1–2 words | 101.95% | Inflates overall WER significantly |
| 3–4 words | ~72% | Model performs best here |
| 5+ words | 73.03% | Handled well |

Mean reference length in the test set is only **3.22 words**. A single wrong word in a 2-word reference immediately yields 50–100% WER — this structural property of OpenSLR-53 inflates the reported WER beyond the model's actual phonetic accuracy.

---

## Repository Structure

```
├── samba-asr-v1.ipynb          # V1 training notebook
├── bangla_mamba_tokenizer.json # V1 BPE tokenizer (vocab=2000)
├── bangla_spm_v2.model         # V2 SentencePiece tokenizer (vocab=4000)
├── bangla_spm_v2.vocab         # V2 vocab list (human-readable)
└── README.md
```

### HuggingFace Resources
- **Checkpoints:** [Anisa206/wav2vec_finetune_bengali_asr](https://huggingface.co/Anisa206/wav2vec_finetune_bengali_asr)
- **Mel dataset:** [tatakae87/mels-dataset](https://huggingface.co/datasets/tatakae87/mels-dataset)

---

## Hardware & Reproducibility

| Item | Detail |
|------|--------|
| GPU | Kaggle T4, 16GB VRAM |
| Session limit | ~12 hours — checkpoint saved after every shard |
| Time per epoch | ~48 min (36 train + 12 val) |
| Sessions for V1 | ~2 Kaggle sessions (16 epochs) |
| `mamba-ssm` | Not installable on Kaggle — parallel scan implemented from scratch |
| `PYTORCH_CUDA_ALLOC_CONF` | Must be set before model loads to prevent OOM |

To resume training across sessions, the checkpoint system saves model, optimizer, scheduler, and scaler state after every epoch. Set `RUN_EPOCH = epoch_completed + 1` at the top of the training cell.

---

## Requirements

```
torch
torchaudio
tokenizers          # V1 tokenizer
sentencepiece       # V2 tokenizer
pandas
tqdm
jiwer
```

---

## Citation

This work is inspired by:

> Shakhadri, S. A. G., Kruthika KR, & Angadi, K. B. (2025). *Samba-ASR: State-Of-The-Art Speech Recognition Leveraging Structured State-Space Models*. arXiv:2501.02832.

Dataset:

> OpenSLR-53: Bengali ASR corpus. https://www.openslr.org/53/

