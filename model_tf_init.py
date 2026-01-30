import argparse
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import subprocess
from safetensors.torch import load_file

from transformers import (
    WhisperFeatureExtractor,
    WhisperModel,
    Trainer,
    TrainingArguments,
    EvalPrediction,
    EarlyStoppingCallback,
)

from transformers.trainer_utils import get_last_checkpoint


# ============================================================
#                   FFmpeg FLAC Loader
# ============================================================

def load_flac_ffmpeg(path, target_sr=16000):
    cmd = [
        "ffmpeg", "-i", path,
        "-f", "f32le",
        "-ac", "1",
        "-ar", str(target_sr),
        "pipe:1",
        "-loglevel", "quiet"
    ]
    out = subprocess.run(cmd, stdout=subprocess.PIPE).stdout
    audio_np = np.frombuffer(out, dtype=np.float32).copy()
    wave = torch.from_numpy(audio_np).unsqueeze(0)
    return wave, target_sr


# ============================================================
#                        DATASET (P5 only)
# ============================================================

class MultiAudioDataset(Dataset):
    """
    TSV Format:
    part5_merged_path    score_norm
    """
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path, sep="\t")
        self.sample_rate = 16000

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        audio_path = row["part5_merged_path"]

        wave, sr = load_flac_ffmpeg(audio_path, target_sr=self.sample_rate)
        wave = wave.squeeze(0).float()

        label = float(row["score_norm"])
        return {"part5": wave, "label": label}


# ============================================================
#               Collator (P5 only)
# ============================================================

class MultiAudioDataCollator:
    def __call__(self, batch):
        part5 = [item["part5"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        return {"part5": part5, "labels": labels}


# ============================================================
#               Positional Encoding
# ============================================================

def sinusoidal_position_encoding(seq_len, d_model, device):
    pos = torch.arange(seq_len, dtype=torch.float, device=device).unsqueeze(1)
    i   = torch.arange(d_model, dtype=torch.float, device=device).unsqueeze(0)

    angle_rates = 1 / (10000 ** (2 * (i // 2) / d_model))
    angles = pos * angle_rates

    enc = torch.zeros((seq_len, d_model), device=device)
    enc[:, 0::2] = torch.sin(angles[:, 0::2])
    enc[:, 1::2] = torch.cos(angles[:, 1::2])
    return enc


# ============================================================
#               Whisper + Transformer (P5 only)
# ============================================================

class MultiAudioWhisperModel(nn.Module):
    def __init__(self, whisper_name="openai/whisper-small", chunk_duration=10.0):
        super().__init__()

        self.whisper = WhisperModel.from_pretrained(whisper_name)
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(whisper_name)

        self.sample_rate = 16000
        self.chunk_samples = int(chunk_duration * self.sample_rate)
        hidden = self.whisper.config.d_model

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=4 * hidden,
            activation="relu",
            dropout=0.05,
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.fc = nn.Linear(hidden, 1)

    # ----------------------
    #     forward
    # ----------------------
    def forward(self, part5, labels=None):
        device = next(self.whisper.parameters()).device
        batch_size = len(part5)
        preds = []

        for i in range(batch_size):

            audio = part5[i]
            audio_np = audio.cpu().numpy()
            total_len = len(audio_np)
            num_chunks = int(np.ceil(total_len / self.chunk_samples))

            chunk_embs = []

            for j in range(num_chunks):
                start = j * self.chunk_samples
                end = min((j+1)*self.chunk_samples, total_len)
                audio_chunk = audio_np[start:end]

                # Whisper feature extraction
                inputs = self.feature_extractor(
                    audio_chunk,
                    sampling_rate=self.sample_rate,
                    return_tensors="pt"
                )
                feats = inputs.input_features.to(device)

                enc = self.whisper.encoder(feats)
                hidden = enc.last_hidden_state 
                emb = hidden.mean(dim=1)
                chunk_embs.append(emb)

            if len(chunk_embs) == 0:
                combined = torch.zeros((1, self.whisper.config.d_model), device=device)
            else:
                seq = torch.cat(chunk_embs, dim=0)
                S = seq.shape[0]

                pe = sinusoidal_position_encoding(S, seq.shape[1], device)
                seq = seq + pe
                seq = seq.unsqueeze(1)       

                out = self.transformer(seq)
                combined = out.mean(dim=0)  

            pred = self.fc(combined)
            preds.append(pred.squeeze(0))

        preds = torch.cat(preds, dim=0)

        loss = None
        if labels is not None:
            labels = labels.to(device, dtype=torch.float32)
            loss = 100 * torch.sqrt(
                nn.functional.mse_loss(preds, labels) + 1e-6
            )

        return {"loss": loss, "logits": preds} if loss is not None else {"logits": preds}


# ============================================================
#                     Metrics
# ============================================================

def compute_metrics(eval_pred: EvalPrediction):
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    preds = logits.flatten()

    preds = preds + 4.0
    labels = labels + 4.0

    preds = np.clip(preds, 2, 5.5)
    rmse = np.sqrt(np.mean((preds - labels)**2))
    acc = (np.rint(preds) == labels).mean()

    return {"rmse": rmse, "accuracy": acc}


# ============================================================
#                       MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tsv", type=str, required=True)
    parser.add_argument("--dev_tsv", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--chunk_sec", type=float, default=10.0) 
    parser.add_argument("--output_dir", type=str, default="p5_debug_output")
    parser.add_argument(
        "--init_ckpt",
        type=str,
        default=None,
        help="Optional checkpoint path to initialize model weights from (for staged curriculum).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = MultiAudioDataset(args.train_tsv)
    dev_dataset   = MultiAudioDataset(args.dev_tsv)
    collator      = MultiAudioDataCollator()

    model = MultiAudioWhisperModel(
        chunk_duration=args.chunk_sec
    ).to(device)

    if args.init_ckpt is not None:
        ckpt_path = args.init_ckpt
        print(f"Initializing model weights from: {ckpt_path}")
        if os.path.isdir(ckpt_path):
            has_model_file = any(
                os.path.exists(os.path.join(ckpt_path, fname))
                for fname in ["model.safetensors", "pytorch_model.bin"]
            )
            if not has_model_file:
                sub_ckpts = [
                    d for d in os.listdir(ckpt_path)
                    if d.startswith("checkpoint-")
                ]
                if sub_ckpts:
                    sub_ckpts = sorted(
                        sub_ckpts,
                        key=lambda x: int(x.split("-")[1])
                    )
                    ckpt_path = os.path.join(ckpt_path, sub_ckpts[-1])
                    print(f"  Using last checkpoint dir: {ckpt_path}")
        safe_path = os.path.join(ckpt_path, "model.safetensors")
        bin_path = os.path.join(ckpt_path, "pytorch_model.bin")
        if os.path.exists(safe_path):
            print(f"  Loading safetensors: {safe_path}")
            state_dict = load_file(safe_path)
        elif os.path.exists(bin_path):
            print(f"  Loading bin weights: {bin_path}")
            state_dict = torch.load(bin_path, map_location="cpu")
        else:
            raise FileNotFoundError(
                f"No model.safetensors or pytorch_model.bin found in {ckpt_path}"
            )

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print("  Loaded state_dict. Missing keys:", len(missing),
              "Unexpected keys:", len(unexpected))

    training_args = TrainingArguments(
        output_dir=args.output_dir,

        # early stoping by steps
        eval_strategy="steps", 
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=2,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        warmup_ratio=0.05,
        fp16=True,
        load_best_model_at_end=True,
        save_total_limit=2,
        metric_for_best_model="rmse",
        greater_is_better=False,
        logging_steps=50,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=3,
            early_stopping_threshold=0.0001
        )],
    )


    # last = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None

    # trainer.train(resume_from_checkpoint=last)
    trainer.train()
    trainer.evaluate()
    trainer.save_model(args.output_dir)

    print("Training completed.")


if __name__ == "__main__":
    main()
