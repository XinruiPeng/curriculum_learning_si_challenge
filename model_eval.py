import argparse
import os
import pandas as pd
import numpy as np
import torch
from transformers import Trainer, TrainingArguments
from model_tf_init import MultiAudioDataset, MultiAudioDataCollator, MultiAudioWhisperModel
from safetensors.torch import load_file

def run_inference(model_path, dataset_path, batch_size=1, chunk_sec=30.0):

    print("Loading dataset:", dataset_path)
    dataset = MultiAudioDataset(dataset_path)
    collator = MultiAudioDataCollator()

    root_safe = os.path.join(model_path, "model.safetensors")
    root_bin  = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(root_safe) or os.path.exists(root_bin):
        if os.path.exists(root_safe):
            weight_path = root_safe
        else:
            weight_path = root_bin
        print("Using root best model:", weight_path)
    else:
        print("Searching checkpoints...")
        ckpts = [d for d in os.listdir(model_path) if d.startswith("checkpoint-")]
        if not ckpts:
            raise FileNotFoundError("No model.safetensors")
        ckpts = sorted(ckpts, key=lambda x: int(x.split("-")[1]))
        best_ckpt = ckpts[-1]
        checkpoint_dir = os.path.join(model_path, best_ckpt)
        print("Using checkpoint:", checkpoint_dir)
        root_safe = os.path.join(checkpoint_dir, "model.safetensors")
        root_bin  = os.path.join(checkpoint_dir, "pytorch_model.bin")
        if os.path.exists(root_safe):
            weight_path = root_safe
        elif os.path.exists(root_bin):
            weight_path = root_bin
        else:
            raise FileNotFoundError("No model weights found in checkpoint dir")
    from safetensors.torch import load_file

    model = MultiAudioWhisperModel(chunk_duration=chunk_sec)
    if weight_path.endswith(".safetensors"):
        state_dict = load_file(weight_path)
    else:
        state_dict = torch.load(weight_path, map_location="cpu")

    model.load_state_dict(state_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    args_eval = TrainingArguments(
        output_dir="./p5_eval_tmp",
        per_device_eval_batch_size=batch_size,
        do_train=False,
        do_eval=False,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args_eval,
        data_collator=collator
    )

    print("Running inference...")
    out = trainer.predict(dataset)

    return out.predictions.flatten(), out.label_ids

def save_difficulty_tsv(dataset_path, preds_raw, labels_raw, output_path):
    """
    add pred and difficult to a tsv
    """

    df = pd.read_csv(dataset_path, sep="\t")

    df["pred_norm"] = preds_raw
    df["true_norm"] = labels_raw

    #  +4.0 score_norm → score_raw
    df["pred_score"] = np.clip(df["pred_norm"] + 4.0, 2.0, 5.5)
    df["true_score"] = df["true_norm"] + 4.0

    # difficulty = | raw_pred - raw_label | 
    df["difficulty"] = np.abs(df["pred_norm"] - df["true_norm"])

    df.to_csv(output_path, sep="\t", index=False)
    print("Difficulty TSV saved to:", output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model (p5_baseline_output)")
    parser.add_argument("--dataset_path", type=str, required=True, help="train_P5_full_train.tsv")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--save_path", type=str, default="train_P5_with_difficulty.tsv")
    parser.add_argument("--chunk_sec", type=float, default=30.0)
    args = parser.parse_args()
    preds_raw, labels_raw = run_inference(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        chunk_sec=args.chunk_sec
    )

    save_difficulty_tsv(
        dataset_path=args.dataset_path,
        preds_raw=preds_raw,
        labels_raw=labels_raw,
        output_path=args.save_path
    )


if __name__ == "__main__":
    main()
