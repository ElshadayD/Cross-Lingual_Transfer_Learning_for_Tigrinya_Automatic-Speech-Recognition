Cross-Lingual Transfer Learning for Tigrinya Automatic Speech Recognition

Highlights
Adapting Amharic-finetuned models to Tigrinya with only ~22 hours of speech outperforms the multilingual EthioASR benchmark (31.86% WER), which was trained on roughly 8x more Tigrinya-relevant data (~181–197 hours).
A custom Tigrinya tokenizer consistently improves results, both zero-shot and after adaptation.
LoRA wins in the very-low-data regime (2–4 h); full fine-tuning wins from ~8 h upward.
Whisper-small-am outperforms wav2vec2-large-xlsr-53-amharic at every data size under both adaptation methods.
Best overall model	WER	CER
Whisper-small-Amharic + Tigrinya tokenizer + full fine-tuning + 22 h	26.2%	11.0%
wav2vec2-large-xlsr-53-amharic + Tigrinya tokenizer + full fine-tuning + 22 h	28.3%	15.0%
EthioASR benchmark (w2v-BERT-2.0, 600M)	31.86%	16.32%
Background

Tigrinya is a Semitic language written in the Ge'ez script (an abugida) with roughly 10 million speakers, yet it has very few public speech datasets and benchmark ASR studies. Amharic and Tigrinya share phonological characteristics, and public Amharic-adapted ASR models exist, which makes Amharic a natural transfer source.

This project asks four research questions:

RQ1: How does tokenizer selection affect zero-shot performance of multilingual pretrained and Amharic-adapted models?
RQ2: How does the fine-tuning strategy (full fine-tuning vs. LoRA) affect Amharic-adapted models on Tigrinya?
RQ3: How do Amharic-adapted Tigrinya models compare with the EthioASR benchmark?
RQ4: How much Tigrinya speech is needed to reach EthioASR-level performance?
Dataset

The study uses the preprocessed Tigrinya read-speech corpus from Abate et al. (2020). No new data was collected, and the original splits were used unchanged in all experiments.

Split	Utterances	Duration
Train	11,305	~22 h
Dev	511	~1 h
Test	507	~1 h
Total	12,323	

Preprocessing: audio is already 16 kHz; amplitude normalization was applied. Text had already undergone character normalization.

Smaller training conditions (2, 4, 8, 16 h) are subsets of the 22 h training set. Dev and test sets are fixed.

Models
Model	Architecture	Params	Role
Wav2Vec2-XLS-R-300M	CTC Transformer	315M	Multilingual baseline
MMS-1B-All	CTC Transformer	1B	Multilingual baseline
Whisper-Large-V3	Seq2Seq Transformer	1.55B	Multilingual baseline
wav2vec2-large-xlsr-53-amharic	CTC Transformer	315M	Amharic-adapted source
whisper-small-am	Seq2Seq Transformer	244M	Amharic-adapted source
Ethio-ASR-Multilingual-600M	CTC (w2v-BERT-2.0)	600M	Benchmark
Experiments

Seven controlled experiments, all evaluated with WER and CER on the same held-out test set:

Exp	Models	Strategy	Tokenizer	Tigrinya data
1	XLS-R-300M, MMS-1B-All, Whisper-Large-V3	Zero-shot	Default	0 h
2	XLS-R-300M, MMS-1B-All, Whisper-Large-V3	Zero-shot	Custom	0 h
3	Amharic wav2vec2, Amharic Whisper	Zero-shot	Default	0 h
4	Amharic wav2vec2, Amharic Whisper	Zero-shot	Custom	0 h
5	Ethio-ASR-Multilingual-600M	Zero-shot	Default	0 h
6	Amharic wav2vec2, Amharic Whisper	Full fine-tuning	Custom	2, 4, 8, 16, 22 h
7	Amharic wav2vec2, Amharic Whisper	LoRA	Custom	2, 4, 8, 16, 22 h
Results
Zero-shot (Experiments 1–4)
Model	Default tokenizer WER / CER	Custom tokenizer WER / CER
Wav2Vec2-XLS-R-300M	137.3 / 89.2	129.0 / 86.2
Whisper-Large-V3	113.9 / 86.4	101.1 / 84.3
MMS-1B-All	97.3 / 75.1	91.7 / 72.4
wav2vec2-large-xlsr-53-amharic	113.5 / 46.2	86.35 / 35.59
whisper-small-am	90.97 / 42.3	71.44 / 20.44

Multilingual models alone are unusable for Tigrinya (WER > 90%). Amharic-adapted models cut character errors dramatically, and the custom tokenizer helps further, but zero-shot WER remains above 70%, so target-language fine-tuning is still needed.

Full fine-tuning (Experiment 6), WER % / CER %
Hours	Wav2Vec2-Amharic	Whisper-Amharic
2	92.3 / 79.0	87.1 / 71.0
4	84.1 / 66.0	82.5 / 70.4
8	67.1 / 44.2	54.9 / 21.3
16	43.1 / 32.7	36.9 / 17.0
22	28.3 / 15.0	26.2 / 11.0
LoRA fine-tuning (Experiment 7), WER % / CER %
Hours	Wav2Vec2-Amharic	Whisper-Amharic
2	87.4 / 77.6	81.0 / 64.0
4	75.9 / 64.3	76.4 / 61.9
8	68.9 / 46.2	56.8 / 25.1
16	45.5 / 34.0	37.7 / 19.0
22	30.0 / 15.3	28.2 / 15.0
