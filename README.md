# Cross-Lingual Transfer Learning for Tigrinya Automatic Speech Recognition

**Amharic-to-Tigrinya Transfer Learning for Low-Resource Automatic Speech Recognition (ASR)**

## Overview

Tigrinya is a Semitic language spoken by approximately 10 million people, yet publicly available speech datasets and ASR resources remain limited. This project investigates cross-lingual transfer learning from Amharic, a related language, to improve Tigrinya speech recognition with limited training data.

The study evaluates multilingual pretrained and Amharic-adapted speech recognition models, comparing different tokenization strategies and fine-tuning approaches, including full fine-tuning and Low-Rank Adaptation (LoRA).

The main objective is to determine how effectively existing Amharic ASR models can be adapted to Tigrinya and how much target-language speech data is required to achieve competitive recognition performance.

## Key Highlights

- **Outperformed EthioASR:** Achieved 26.2% WER using only approximately 22 hours of Tigrinya speech, compared to the EthioASR benchmark of 31.86%.
- **Custom Tokenizer:** A Tigrinya-specific tokenizer consistently improved recognition performance in both zero-shot and fine-tuning experiments.
- **Low-Resource Adaptation:** LoRA performed better in the very-low-data settings (2–4 hours), while full fine-tuning achieved better results with 8 hours or more.
- **Model Comparison:** Whisper-small-Amharic consistently outperformed wav2vec2-large-xlsr-53-amharic across all evaluated data sizes and adaptation strategies.
- **Efficient Transfer Learning:** Demonstrated that adapting an existing Amharic ASR model can achieve competitive Tigrinya recognition without requiring large-scale target-language training data.

## Best Results

| Model | WER (%) | CER (%) |
|---|---:|---:|
| Whisper-small-Amharic (22h, Full Fine-tuning) | **26.2** | **11.0** |
| wav2vec2-Amharic (22h, Full Fine-tuning) | 28.3 | 15.0 |
| EthioASR (Multilingual Benchmark) | 31.86 | 16.32 |

Both adapted Amharic models outperformed the EthioASR benchmark on the evaluated test set.

## Research Questions

This study investigates four main research questions:

1. **RQ1:** How does tokenizer selection affect the zero-shot performance of multilingual pretrained and Amharic-adapted models?
2. **RQ2:** How do full fine-tuning and LoRA compare when adapting Amharic ASR models to Tigrinya?
3. **RQ3:** How do adapted Amharic models compare with the EthioASR benchmark?
4. **RQ4:** How much Tigrinya speech data is required to achieve performance comparable to or better than EthioASR?

## Dataset

The experiments use the preprocessed Tigrinya read-speech corpus from Abate et al. (2020). No additional speech data was collected, and the original dataset splits were maintained throughout the experiments.

| Dataset Split | Utterances | Duration |
|---|---:|---:|
| Training | 11,305 | ~22 hours |
| Development | 511 | ~1 hour |
| Test | 507 | ~1 hour |
| **Total** | **12,323** | **~24 hours** |

### Preprocessing

- Audio sampled at 16 kHz.
- Amplitude normalization applied.
- Original character-normalized transcripts retained.
- Smaller training subsets of 2, 4, 8, and 16 hours created from the original 22-hour training set.
- Development and test sets kept fixed across all experiments.

## Models

Six model configurations were investigated, covering multilingual pretrained models, Amharic-adapted models, and the EthioASR benchmark.

| Model | Architecture | Parameters | Role |
|---|---|---:|---|
| Wav2Vec2-XLS-R-300M | CTC Transformer | 315M | Multilingual baseline |
| MMS-1B-All | CTC Transformer | 1B | Multilingual baseline |
| Whisper-Large-V3 | Seq2Seq Transformer | 1.55B | Multilingual baseline |
| wav2vec2-large-xlsr-53-amharic | CTC Transformer | 315M | Amharic-adapted model |
| whisper-small-am | Seq2Seq Transformer | 244M | Amharic-adapted model |
| EthioASR-Multilingual-600M | CTC (w2v-BERT 2.0) | 600M | Benchmark |

## Experimental Setup

Seven controlled experiments were conducted to investigate tokenizer selection, cross-lingual transfer, and adaptation strategies.

| Experiment | Models | Strategy | Tokenizer | Data |
|---|---|---|---|---|
| 1 | XLS-R, MMS, Whisper-Large-V3 | Zero-shot | Default | 0h |
| 2 | XLS-R, MMS, Whisper-Large-V3 | Zero-shot | Custom | 0h |
| 3 | Amharic wav2vec2, Whisper | Zero-shot | Default | 0h |
| 4 | Amharic wav2vec2, Whisper | Zero-shot | Custom | 0h |
| 5 | EthioASR | Zero-shot | Default | 0h |
| 6 | Amharic wav2vec2, Whisper | Full fine-tuning | Custom | 2–22h |
| 7 | Amharic wav2vec2, Whisper | LoRA | Custom | 2–22h |

All experiments were evaluated using Word Error Rate (WER) and Character Error Rate (CER) on the same held-out test set.

## Results

### 1. Zero-Shot Evaluation (Experiments 1–4)

The zero-shot experiments examined the performance of multilingual and Amharic-adapted models without Tigrinya fine-tuning.

| Model | Default Tokenizer WER / CER (%) | Custom Tokenizer WER / CER (%) |
|---|---:|---:|
| Wav2Vec2-XLS-R-300M | 137.3 / 89.2 | 129.0 / 86.2 |
| Whisper-Large-V3 | 113.9 / 86.4 | 101.1 / 84.3 |
| MMS-1B-All | 97.3 / 75.1 | 91.7 / 72.4 |
| wav2vec2-Amharic | 113.5 / 46.2 | 86.35 / 35.59 |
| whisper-small-am | 90.97 / 42.3 | 71.44 / 20.44 |

**Key observations:**
- Multilingual models showed poor zero-shot performance on Tigrinya.
- Amharic-adapted models achieved substantially better character recognition.
- The custom Tigrinya tokenizer improved both WER and CER across all evaluated models.
- Despite these improvements, zero-shot performance remained insufficient for practical recognition, motivating further adaptation.

### 2. Full Fine-Tuning (Experiment 6)

Both Amharic-adapted models were fine-tuned using different amounts of Tigrinya speech data.

**WER (%) / CER (%)**

| Training Data | wav2vec2-Amharic | Whisper-Amharic |
|---|---:|---:|
| 2 hours | 92.3 / 79.0 | 87.1 / 71.0 |
| 4 hours | 84.1 / 66.0 | 82.5 / 70.4 |
| 8 hours | 67.1 / 44.2 | 54.9 / 21.3 |
| 16 hours | 43.1 / 32.7 | 36.9 / 17.0 |
| 22 hours | 28.3 / 15.0 | **26.2 / 11.0** |

### 3. LoRA Fine-Tuning (Experiment 7)

LoRA was evaluated as a parameter-efficient alternative to full fine-tuning, particularly in limited-data settings.

**WER (%) / CER (%)**

| Training Data | wav2vec2-Amharic | Whisper-Amharic |
|---|---:|---:|
| 2 hours | 87.4 / 77.6 | 81.0 / 64.0 |
| 4 hours | 75.9 / 64.3 | 76.4 / 61.9 |
| 8 hours | 68.9 / 46.2 | 56.8 / 25.1 |
| 16 hours | 45.5 / 34.0 | 37.7 / 19.0 |
| 22 hours | 30.0 / 15.3 | 28.2 / 15.0 |

### 4. Full Fine-Tuning vs. LoRA

The comparison reveals an important relationship between training data availability and adaptation strategy.

- **2–4 hours:** LoRA generally achieved better results than full fine-tuning.
- **8–22 hours:** Full fine-tuning consistently achieved better results.
- **Whisper-small-Amharic:** Maintained the best performance across both adaptation approaches.

These findings suggest that the choice of fine-tuning strategy should consider the amount of available target-language speech data.

## Evaluation Metrics

Two standard ASR evaluation metrics were used:

- **Word Error Rate (WER):** Measures the proportion of word-level substitutions, deletions, and insertions.
- **Character Error Rate (CER):** Measures recognition errors at the character level.

Both metrics were used to assess transcription quality across all experimental configurations.

## Technologies and Tools

- Python
- PyTorch
- Hugging Face Transformers
- Wav2Vec2 / XLS-R
- Whisper
- MMS
- SentencePiece / BPE Tokenization
- LoRA (Parameter-Efficient Fine-Tuning)
- Automatic Speech Recognition Evaluation (WER and CER)

## Conclusion

This study demonstrates the potential of cross-lingual transfer learning for improving ASR in low-resource languages such as Tigrinya.

By adapting Amharic-pretrained speech recognition models and introducing a custom Tigrinya tokenizer, the study achieved better recognition performance than the evaluated EthioASR benchmark using approximately 22 hours of Tigrinya speech.

The results highlight the importance of language-specific tokenization, model selection, and fine-tuning strategy when developing ASR systems for languages with limited speech resources.

## Research Contribution

This work contributes to low-resource speech recognition research by:

- Investigating Amharic-to-Tigrinya cross-lingual transfer learning.
- Comparing multilingual pretrained and language-adapted ASR models.
- Evaluating custom Tigrinya tokenization strategies.
- Comparing full fine-tuning and LoRA under different data constraints.
- Investigating the amount of target-language data required for competitive ASR performance.


Research Interests: Natural Language Processing, Automatic Speech Recognition, Cross-Lingual Transfer Learning, Low-Resource Languages, and Speech Technologies.

