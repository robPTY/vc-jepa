#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data.cached_tvsd import CachedTVSDDataset
from evals.metrics import channel_metrics, correlation_ceiling, noise_statistics, score_mse
from train_decoder import global_features, load_models, readout


# ----------------------------------
# Matched query and candidate order
# ----------------------------------
@torch.inference_mode()
def predict(state, device, task):
    cfg = OmegaConf.create(state["config"])
    data = CachedTVSDDataset(cfg, "test")
    representation = cfg.get("decoder_representation")
    if representation != "dino":
        encoder, predictor = load_models(state, device)
    latent = task == "retrieval" and "decoder" not in state
    if task == "encoding" and "decoder" not in state:
        raise ValueError("Encoding requires a fitted response decoder")
    if not latent:
        head = readout(cfg, data.responses.shape[1]).to(device).eval()
        head.load_state_dict(state["decoder"])

    queries, candidates = [], []
    for batch in DataLoader(data, batch_size=cfg.bs):
        x = batch["stimulus_features"].to(device)
        y = batch["neural_response"].to(device)
        if latent:
            queries.append(encoder(y, batch["population_id"].to(device)).cpu())
            candidates.append(predictor(x).cpu())
        else:
            if representation == "dino":
                features = global_features(x)
            elif representation == "tokens":
                features = predictor.forward_tokens(x)
            else:
                features = predictor(x)
            queries.append(y.cpu())
            candidates.append(head(features).cpu())
    return data.image_ids, torch.cat(queries), torch.cat(candidates)


# ----------------------------------
# Image retrieval
# ----------------------------------
def rank_candidates(queries, candidates, batch_size, metric="mse"):
    """Rank by MSE or cosine distance; exact ties use candidate order, never true identity."""
    if metric not in ("mse", "cosine"):
        raise ValueError("metric must be mse or cosine")
    orders, distances = [], []
    candidates = candidates.double()
    if metric == "cosine":
        candidates = torch.nn.functional.normalize(candidates, dim=1)
    for batch in queries.split(batch_size):
        if metric == "cosine":
            batch = torch.nn.functional.normalize(batch.double(), dim=1)
            distance = (1 - batch @ candidates.T).clamp(0, 2)
        else:
            distance = torch.cdist(batch.double(), candidates, compute_mode="donot_use_mm_for_euclid_dist") ** 2
        order = torch.argsort(distance, dim=1, stable=True)
        if metric == "mse":
            distance = distance / candidates.shape[1]
        orders.append(order.cpu().numpy())
        distances.append(distance.gather(1, order).cpu().numpy())
    order, distance = np.concatenate(orders), np.concatenate(distances)
    ranks = np.argmax(order == np.arange(len(queries))[:, None], axis=1) + 1
    return order, distance, ranks


def retrieval(ids, queries, candidates, output, metric):
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Retrieval requires unique image identities")
    order, distance, ranks = rank_candidates(queries, candidates, 256, metric)
    np.savez_compressed(output / "rankings.npz", image_id=ids, order=order, distance=distance, ranks=ranks)
    scores = {"metric": "cosine_distance" if metric == "cosine" else "mean_squared_distance",
              "queries": len(ids), "candidates": len(ids), "tie_policy": "stable candidate order",
              "mean_rank": float(ranks.mean()), "median_rank": float(np.median(ranks)),
              "mean_reciprocal_rank": float((1 / ranks).mean())}
    for k in (1, 5, 10):
        scores[f"top_{k}_accuracy"] = float((ranks <= k).mean())
    return scores


# ----------------------------------
# Response prediction in MUA units
# ----------------------------------
def encoding(cfg, ids, targets, predictions, output, raw):
    with np.load(cfg["responses_path"]) as store:
        channels = store["channel_id"]
        if cfg["standardize_responses"]:
            predictions = predictions * store["std"] + store["mean"]
            targets = targets * store["std"] + store["mean"]
        repetitions = store["test_repetitions"]
        ceiling = correlation_ceiling(repetitions)
        stats = noise_statistics(repetitions)
    r, mse = channel_metrics(predictions, targets)
    scores = {"mean_pearson": float(np.nanmean(r)), "median_pearson": float(np.nanmedian(r)),
              "mse": float(mse.mean()), "channels": len(channels)}
    feve = score_mse(mse, stats)
    selected = stats["explainable_fraction"] >= 0.15
    if selected.any():
        scores["mean_feve_15pct"] = float(np.nanmean(feve[selected]))
    arrays = dict(feve=feve, explainable_fraction=stats["explainable_fraction"], image_id=ids,
                  channel_id=channels, predicted=predictions, responses=targets,
                  pearson=r, mse=mse, correlation_ceiling=ceiling, pearson_nc=r / ceiling)
    if raw:
        with h5py.File(raw, "r") as source:
            reliability = source["reliab"][:].mean(0)[channels - 1]
        mask = reliability >= 0.1
        arrays["published_reliability"] = reliability
        scores.update(reliable_channels=int(mask.sum()), reliable_pearson=float(np.nanmean(r[mask])),
                      reliable_pearson_nc=float(np.nanmean((r / ceiling)[mask])))
    np.savez_compressed(output / "predictions.npz", **arrays)
    return scores


def evaluate(checkpoint, task, output, device="cuda", metric="cosine", raw=None):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ids, queries, candidates = predict(state, device, task)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if task == "retrieval":
        scores = retrieval(ids, queries, candidates, output, metric)
        cfg = state["config"]
        scores.update(space="response" if "decoder" in state else "latent",
                      training_seed=cfg["seed"], channels=state.get("num_channels", cfg.get("neural_input_dim")),
                      response_protocol=cfg.get("retrieval_protocol"),
                      standardize_responses=cfg["standardize_responses"])
    else:
        scores = encoding(state["config"], ids, queries.numpy(), candidates.numpy(), output, raw)
    scores.update(checkpoint=str(checkpoint), seed=state["config"]["seed"], split="test")
    (output / "summary.json").write_text(json.dumps(scores, indent=2))
    return scores