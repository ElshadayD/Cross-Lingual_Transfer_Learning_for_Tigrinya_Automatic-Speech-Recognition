#!/usr/bin/env python
"""
Full fine-tuning on Tigrinya only, starting from the Amharic fine-tuned model.

    python mms_finetune_tigrinya.py
"""

import os
import re
import glob
import random
import unicodedata
import subprocess
import resource
from collections import Counter

# avoid "Too many open files"
_soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))

import numpy as np
import torch
import torch.nn as nn
import librosa
import jiwer
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from transformers import (Wav2Vec2ForCTC, AutoProcessor, TrainingArguments,
                          Trainer, EarlyStoppingCallback)
from transformers.models.wav2vec2.modeling_wav2vec2 import WAV2VEC2_ADAPTER_SAFE_FILE
from safetensors.torch import load_file, save_file

torch.multiprocessing.set_sharing_strategy("file_system")

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = "/Shared/LacunaSpeech"
MODEL_ID = "facebook/mms-1b-all"
AMH_FINAL_DIR = "mms-amh-finetuned/final"
LANG = "tir"
SR = 16000

TRAIN_TEXT = f"{ROOT}/SupervisedASR/TIR_ASR/data/train/text"
EVAL_TEXT = f"{ROOT}/SupervisedASR/TIR_ASR/data/eval/text"  # held-out test set
AUDIO_DIRS = [f"{ROOT}/SpeechCorpus/LAC_TIR"]

OUT_DIR = "mms-amh-tir-finetuned"

LEARNING_RATE = 3e-5
EPOCHS = 15
PER_DEVICE_BATCH = 4
GRAD_ACCUM = 4
EVAL_EVERY = 200
WARMUP_STEPS = 100
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_THRESHOLD = 0.001
NUM_WORKERS = 4
DEV_SIZE = 300
MIN_SEC, MAX_SEC = 0.5, 20.0
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
SEED = 42

# no "aar": MMS has no Afar adapter
OTHER_LANGS = ["amh", "orm", "sid", "som",
               "wal-script_ethiopic", "wal-script_latin"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =========================================================
# HELPERS
# =========================================================


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    out = []
    for ch in text:
        if ch in "'’‘ʼ`":
            out.append("'")
        elif unicodedata.category(ch)[0] in ("P", "S"):
            out.append(" ")
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def read_text_file(path):
    items = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                items.append((parts[0], parts[1]))
    return items


def index_audio(dirs):
    idx = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if p.lower().endswith(AUDIO_EXTS):
                idx[os.path.splitext(os.path.basename(p))[0]] = p
    return idx


def find_audio(utt_id, idx):
    """Exact match, else a suffix match only if it is unambiguous."""
    if utt_id in idx:
        return idx[utt_id]
    hits = [p for s, p in idx.items() if s.endswith(utt_id) or utt_id.endswith(s)]
    return hits[0] if len(hits) == 1 else None


def duration(path):
    try:
        return sf.info(path).duration
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return None


def load_audio(path):
    """16 kHz mono float32."""
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        return wav
    except Exception:
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
             "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"cannot decode {path}")
        return np.frombuffer(res.stdout, dtype=np.float32).copy()


def original_adapter(code):
    """Adapter + CTC head weights from the untouched MMS checkpoint."""
    base = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    base.load_adapter(code, force_load=True)
    return {k: v.detach().cpu().clone() for k, v in base._get_adapters().items()}


# =========================================================
# PROCESSOR AND DATA
# =========================================================

processor = AutoProcessor.from_pretrained(MODEL_ID, target_lang=LANG)
processor.tokenizer.set_target_lang(LANG)
VOCAB = set(processor.tokenizer.get_vocab())
print(f"Tigrinya vocabulary size: {len(VOCAB)}")

dropped = Counter()


def clean_for_vocab(text):
    out = []
    for ch in normalize(text):
        if ch == " " or ch in VOCAB:
            out.append(ch)
        else:
            dropped[ch] += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


audio_idx = index_audio(AUDIO_DIRS)
print(f"Indexed {len(audio_idx)} audio files")

eval_rows = read_text_file(EVAL_TEXT)
eval_ids = {u for u, _ in eval_rows}

records, skipped = [], Counter()
for u, t in tqdm(read_text_file(TRAIN_TEXT), desc="Scanning train"):
    if u in eval_ids:
        skipped["in eval set"] += 1
        continue
    p = find_audio(u, audio_idx)
    if p is None:
        skipped["no audio"] += 1
        continue
    txt = clean_for_vocab(t)
    if not txt:
        skipped["empty text"] += 1
        continue
    d = duration(p)
    if d is None or not (MIN_SEC <= d <= MAX_SEC):
        skipped["bad length"] += 1
        continue
    records.append({"path": p, "text": txt})

print("Skipped:", dict(skipped))
if dropped:
    print("Characters dropped:", dropped.most_common(15))

random.shuffle(records)
dev_records, train_records = records[:DEV_SIZE], records[DEV_SIZE:]
print(f"Train: {len(train_records)}  Dev: {len(dev_records)}")
assert train_records, "No training data: check TRAIN_TEXT and AUDIO_DIRS"


class ASRDataset(torch.utils.data.Dataset):
    def __init__(self, recs):
        self.recs = recs

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        for _ in range(20):
            r = self.recs[i]
            try:
                wav = load_audio(r["path"])
                if len(wav) < int(MIN_SEC * SR):
                    raise RuntimeError("audio too short")
                break
            except Exception as e:
                with open("bad_audio_tir.txt", "a") as f:
                    f.write(f"{r['path']}\t{str(e)[:150]}\n")
                i = random.randrange(len(self.recs))
        else:
            raise RuntimeError("20 consecutive unreadable audio files")

        iv = processor.feature_extractor(wav, sampling_rate=SR).input_values[0]
        return {"input_values": iv,
                "labels": processor.tokenizer(r["text"]).input_ids}


def collate(features):
    batch = processor.feature_extractor.pad(
        [{"input_values": f["input_values"]} for f in features],
        padding=True, return_tensors="pt", return_attention_mask=True)
    lab = processor.tokenizer.pad(
        [{"input_ids": f["labels"]} for f in features],
        padding=True, return_tensors="pt")
    batch["labels"] = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
    return batch


# =========================================================
# MODEL
# =========================================================

print(f"Starting from: {AMH_FINAL_DIR}")

model = Wav2Vec2ForCTC.from_pretrained(
    AMH_FINAL_DIR,
    attention_dropout=0.0, hidden_dropout=0.0, feat_proj_dropout=0.0,
    layerdrop=0.0, ctc_loss_reduction="mean", ctc_zero_infinity=True)

# swap in the pretrained Tigrinya adapter and CTC head
weights = original_adapter(LANG)
vocab_size, hidden = weights["lm_head.weight"].shape
model.lm_head = nn.Linear(hidden, vocab_size)
result = model.load_state_dict(weights, strict=False)
assert not result.unexpected_keys, result.unexpected_keys[:5]

model.config.vocab_size = vocab_size
model.config.pad_token_id = processor.tokenizer.pad_token_id
assert vocab_size == len(processor.tokenizer), (vocab_size, len(processor.tokenizer))

model.freeze_feature_encoder()
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {n_train/1e6:.1f}M")


def compute_metrics(pred):
    ids = np.argmax(pred.predictions, axis=-1)
    labels = pred.label_ids.copy()
    labels[labels == -100] = processor.tokenizer.pad_token_id
    hyps = [normalize(h) for h in processor.batch_decode(ids)]
    refs = [normalize(r) for r in processor.batch_decode(labels, group_tokens=False)]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    refs, hyps = [r for r, _ in pairs], [h for _, h in pairs]
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps)}


# =========================================================
# TRAIN
# =========================================================

args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    eval_strategy="steps", eval_steps=EVAL_EVERY,
    save_strategy="steps", save_steps=EVAL_EVERY, save_total_limit=2,
    logging_steps=25,
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=WARMUP_STEPS,
    lr_scheduler_type="linear",
    fp16=torch.cuda.is_available(),
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    remove_unused_columns=False,
    dataloader_num_workers=NUM_WORKERS,
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=args,
    data_collator=collate,
    train_dataset=ASRDataset(train_records),
    eval_dataset=ASRDataset(dev_records),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(EARLY_STOPPING_PATIENCE,
                                     EARLY_STOPPING_THRESHOLD)],
)

trainer.train()
print("Best checkpoint:", trainer.state.best_model_checkpoint)
print("Best validation WER:", trainer.state.best_metric)

# =========================================================
# SAVE AND PACKAGE ADAPTERS
# =========================================================

final_dir = os.path.join(OUT_DIR, "final")
trainer.save_model(final_dir)
processor.save_pretrained(final_dir)


def adapter_path(folder, code):
    return os.path.join(folder, WAV2VEC2_ADAPTER_SAFE_FILE.format(code))


save_file(trainer.model._get_adapters(), adapter_path(final_dir, LANG),
          metadata={"format": "pt"})

for code in OTHER_LANGS:
    amh_file = adapter_path(AMH_FINAL_DIR, "amh")
    if code == "amh" and os.path.isfile(amh_file):
        w = load_file(amh_file)  # your fine-tuned Amharic adapter
    else:
        w = original_adapter(code)
    save_file(w, adapter_path(final_dir, code), metadata={"format": "pt"})
    print(f"Packaged adapter: {code}")

# =========================================================
# TEST EVALUATION (TIGRINYA)
# =========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
model = trainer.model.to(device).eval()

items = [(u, t, find_audio(u, audio_idx)) for u, t in eval_rows]
items = [x for x in items if x[2] is not None and normalize(x[1])]
print(f"\nTigrinya test utterances: {len(items)} / {len(eval_rows)}")

ids, refs, hyps = [], [], []

with torch.inference_mode():
    for u, t, p in tqdm(items, desc="Test"):
        try:  # one file at a time: no padding, and one bad file skips only itself
            iv = processor.feature_extractor(
                load_audio(p), sampling_rate=SR,
                return_tensors="pt").input_values.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(iv).logits
            hyp = processor.batch_decode(logits.argmax(-1))[0]
        except Exception as e:
            print(f"{u} failed: {e}")
            continue
        ids.append(u)
        refs.append(normalize(t))
        hyps.append(normalize(hyp))

assert refs, "No test utterances could be evaluated"

wer, cer = jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
print(f"\nTigrinya FULL fine-tuned | N={len(refs)} | "
      f"WER {wer*100:.2f}% | CER {cer*100:.2f}%")

pd.DataFrame({"id": ids, "reference": refs, "prediction": hyps}).to_csv(
    os.path.join(OUT_DIR, "predictions_Tigrinya.csv"), index=False)
pd.DataFrame([{"Language": "Tigrinya", "Init": "amh", "N": len(refs),
               "WER (%)": round(wer * 100, 2), "CER (%)": round(cer * 100, 2)}]
             ).to_csv(os.path.join(OUT_DIR, "results_Tigrinya.csv"), index=False)