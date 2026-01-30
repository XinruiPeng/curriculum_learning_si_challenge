import argparse
import os
import numpy as np
import torch

from safetensors.torch import load_file
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, set_seed
# this is a different version of  model_tf to change the seed to check if planB always better than baseline

from model_tf_init import (
    MultiAudioDataset,
    MultiAudioDataCollator,
    MultiAudioWhisperModel,
    compute_metrics,
)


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
        default=None
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--early_patience", type=int, default=3)
    parser.add_argument("--early_threshold", type=float, default=0.0001)
    parser.add_argument(
        "--no_fp16",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
        bin_path  = os.path.join(ckpt_path, "pytorch_model.bin")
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
        print(
            "  Loaded state_dict. Missing keys:",
            len(missing),
            "Unexpected keys:",
            len(unexpected),
        )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="steps", 
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=2,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        fp16=(not args.no_fp16),
        load_best_model_at_end=True,
        save_total_limit=2,
        metric_for_best_model="rmse",
        greater_is_better=False,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_patience,
                early_stopping_threshold=args.early_threshold,
            )
        ],
    )

    trainer.train()
    trainer.evaluate()
    trainer.save_model(args.output_dir)

    print("Training completed.")


if __name__ == "__main__":
    main()
