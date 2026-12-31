#
# Roberto Aguero
# Created on Thu December 31 2026
# Last Modified: 2026/12/31
#

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.neural_enc import NeuralEncoder
from models.predictor import ViTPredictor


# ----------------------------------
# Rank held-out images by cosine similarity
# ----------------------------------
def retrieval_counts(queries, candidates, labels):
    scores = F.normalize(queries.float(), dim=-1) @ F.normalize(candidates.float(), dim=-1).T
    ranking = scores.argsort(dim=-1, descending=True, stable=True)
    hits = ranking == labels[:, None]
    return {"top1": int(hits[:, :1].sum()), "top5": int(hits[:, :5].sum()),
            "count": len(queries)}, ranking[:, :5]


# ----------------------------------
# Trial-averaged and single-trial retrieval
# ----------------------------------
def evaluate(checkpoint_path, root, device="cuda", batch_size=256):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if cfg["dataset"] != "eeg2" or checkpoint["epoch"] + 1 != cfg["epochs"]:
        raise ValueError("Retrieval requires a completed EEG2-only checkpoint")
    manifest = json.loads((root / "manifest.json").read_text())
    if cfg["pretraining_protocol"] != manifest:
        raise ValueError("Prepared EEG2 protocol differs from checkpoint")
    encoder = NeuralEncoder.from_state_dict(checkpoint["neural_encoder"]).to(device).eval()
    predictor = ViTPredictor(**cfg["vit_config"]).to(device).eval()
    predictor.load_state_dict(checkpoint["predictor"])
    image_ids = np.load(root / "test_image_ids.npy", allow_pickle=False)
    tokens = np.load(root / "test.npy", mmap_mode="r")
    if len(image_ids) != 200 or len(tokens) != len(image_ids):
        raise ValueError("Expected 200 ordered test image candidates")
    results, predictions = [], {}
    with torch.inference_mode(), np.load(root / "statistics.npz", allow_pickle=False) as statistics:
        candidates = torch.cat([predictor(torch.tensor(tokens[start:start + batch_size], device=device,
                                                       dtype=torch.float32))
                                for start in range(0, len(tokens), batch_size)])
        for population, name in enumerate(manifest["populations"]):
            values = np.load(root / f"{name}_test.npy", mmap_mode="r")
            if len(values) != len(image_ids):
                raise ValueError(f"Test response/candidate count mismatch: {name}")
            subject = {"subject": name, "test_repetitions": values.shape[1]}
            for mode in ("averaged_repetitions", "single_trial"):
                observations = values.mean(1) if mode == "averaged_repetitions" else values.reshape(-1, values.shape[-1])
                labels = np.arange(len(image_ids))
                if mode == "single_trial":
                    labels = np.repeat(labels, values.shape[1])
                totals = {"top1": 0, "top5": 0, "count": 0}
                rankings = []
                for start in range(0, len(observations), batch_size):
                    batch = (observations[start:start + batch_size] - statistics[f"{name}_mean"]) / statistics[f"{name}_std"]
                    queries = encoder(torch.tensor(batch, device=device), population)
                    counts, ranking = retrieval_counts(queries, candidates,
                                                       torch.tensor(labels[start:start + batch_size], device=device))
                    for key in totals:
                        totals[key] += counts[key]
                    rankings.append(ranking.cpu().numpy())
                subject[mode] = {"top1": totals["top1"] / totals["count"],
                                 "top5": totals["top5"] / totals["count"], "queries": totals["count"]}
                predictions[f"{name}_{mode}_top5"] = np.concatenate(rankings)
            results.append(subject)
    summary = {"checkpoint": Path(checkpoint_path).name, "seed": cfg["seed"], "epoch": checkpoint["epoch"] + 1,
               "protocol": "Within-subject, shared ten-subject model; 200-way held-out-image cosine retrieval",
               "training_data": manifest["training_data"], "accuracy_units": "fraction",
               "chance": {"top1": 1 / 200, "top5": 5 / 200}, "subjects": results,
               "mean": {mode: {key: float(np.mean([row[mode][key] for row in results]))
                                for key in ("top1", "top5")}
                        for mode in ("averaged_repetitions", "single_trial")}}
    return summary, {"image_ids": image_ids, **predictions}
