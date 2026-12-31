#
# Roberto Aguero
# Created on Thu December 31 2026
# Last Modified: 2026/12/31
#

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.predictor import ViTPredictor


# ----------------------------------
# Frozen features in prepared image order
# ----------------------------------
@torch.no_grad()
def representations(root, manifest, checkpoints, device):
    models = {}
    for name, path in checkpoints.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state["config"]
        if (cfg["dataset"] != "eeg2" or state["epoch"] + 1 != cfg["epochs"]
                or cfg["pretraining_protocol"] != manifest):
            raise ValueError(f"Incompatible or incomplete EEG2 checkpoint: {path}")
        model = ViTPredictor(**cfg["vit_config"])
        model.load_state_dict(state["predictor"])
        models[name] = model.to(device).eval()

    features = {}
    for split in ("train", "test"):
        tokens = np.load(root / f"{split}.npy", mmap_mode="r")
        if len(tokens) != manifest[f"{split}_images"]:
            raise ValueError(f"Unexpected {split} feature count")
        batches = {name: [] for name in ["dino", *models]}
        for i in range(0, len(tokens), 256):
            x = torch.tensor(tokens[i:i + 256], device=device, dtype=torch.float32)
            batches["dino"].append(x[:, 0].clone())
            for name, model in models.items():
                batches[name].append(model(x))
        features[split] = {name: torch.cat(parts) for name, parts in batches.items()}
    return features


# ----------------------------------
# Select readouts by validation MSE
# ----------------------------------
def fit(x, y, train, val, method, seed, epochs):
    torch.manual_seed(seed)
    xm, xs = x[train].mean(0), x[train].std(0).clamp_min(1e-6)
    ym, ys = y[train].mean(0), y[train].std(0).clamp_min(1e-6)
    x, y = (x - xm) / xs, (y - ym) / ys
    xt, yt, xv, yv = x[train], y[train], x[val], y[val]
    ridge = method == "dino-ridge"
    if ridge:
        model = nn.Linear(x.size(1), y.size(1), bias=False).to(x.device)
        gram, rhs = xt.T @ xt, xt.T @ yt
        eye = torch.eye(x.size(1), device=x.device)
        choices = [1., 10., 100., 1000., 10000., 100000., 1000000.]
    else:
        model = nn.Sequential(nn.Linear(x.size(1), 128), nn.GELU(),
                              nn.Linear(128, y.size(1))).to(x.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        choices = range(1, epochs + 1)

    best = float("inf")
    for choice in choices:
        if ridge:
            with torch.no_grad():
                model.weight.copy_(torch.linalg.solve(gram + choice * eye, rhs).T)
        else:
            model.train()
            for idx in torch.randperm(len(xt), device=x.device).split(256):
                loss = nn.functional.mse_loss(model(xt[idx]), yt[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            error = nn.functional.mse_loss(model(xv), yv).item()
        if error < best:
            best, selected = error, choice
            weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    selection = {"val_standardized_mse": best, "alpha" if ridge else "epoch": selected}
    state = dict(weights=weights, x_mean=xm, x_std=xs, y_mean=ym, y_std=ys,
                 method=method, seed=seed, **selection)
    return model, state, selection


# ----------------------------------
# Across-image scores at each electrode and latency
# ----------------------------------
POSTERIOR = "O1 Oz O2 PO7 PO3 POz PO4 PO8 P7 P5 P3 P1 Pz P2 P4 P6 P8".split()


def posterior_scores(arrays, meta):
    electrodes = np.isin(meta["ch_names"], POSTERIOR)
    times = np.rint(np.asarray(meta["times"]) * 1000)
    window = (times >= 0) & (times < 500)
    if electrodes.sum() != 17 or window.sum() != 50:
        raise ValueError("Table 5 requires 17 posterior electrodes and 50 samples in [0, 500) ms")
    scores = {}
    for key in ("pearson", "pearson_nc"):
        values = arrays[key][np.ix_(electrodes, window)]
        scores["posterior_" + key] = float(np.nanmean(values)) if np.isfinite(values).any() else None
    return scores


def score(prediction, target, noise, channels):
    mse = np.mean((prediction - target) ** 2, axis=0)
    x = prediction.astype(np.float64) - prediction.mean(0, dtype=np.float64)
    y = target - target.mean(0)
    variance = target.var(0, ddof=1)
    signal = variance - noise
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))
        reliability = signal / variance
        valid = (reliability >= 0.15) & np.isfinite(r)
        nc = np.where(valid, r / np.sqrt(reliability), np.nan)
        feve = np.where(valid, 1 - (mse - noise) / signal, np.nan)
    arrays = {k: v.reshape(channels, -1) for k, v in
              dict(pearson=r, mse=mse, reliability=reliability, pearson_nc=nc, feve=feve).items()}
    summary = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None
               for k, v in arrays.items()}
    summary["reliable_bins"] = int(valid.sum())
    arrays["pearson_by_time"] = np.nanmean(arrays["pearson"], axis=0)
    arrays["pearson_by_channel"] = np.nanmean(arrays["pearson"], axis=1)
    return summary, arrays


# ----------------------------------
# One shared split and one decoder per subject and method
# ----------------------------------
def run(root, checkpoints, output, device="cuda", epochs=50):
    root, output = Path(root), Path(output)
    manifest = json.loads((root / "manifest.json").read_text())
    report = output / "report"
    report.mkdir(parents=True, exist_ok=True)
    train_ids = np.load(root / "train_image_ids.npy")
    test_ids = np.load(root / "test_image_ids.npy")
    if np.intersect1d(train_ids, test_ids).size:
        raise ValueError("Training and test images overlap")
    indices = np.random.default_rng(0).permutation(len(train_ids))
    val, train = np.split(indices, [len(indices) // 10])
    methods = ["dino-ridge", "dino-mlp", *checkpoints]
    protocol = dict(checkpoints={k: Path(v).name for k, v in checkpoints.items()}, epochs=epochs,
                    decoder_seed=48, split_seed=0, train_images=len(train), validation_images=len(val),
                    test_images=len(test_ids), reliability_threshold=0.15,
                    aggregation="Score across images per electrode/time bin, average bins then subjects")
    np.savez(report / "split.npz", train=train_ids[train], validation=train_ids[val], test=test_ids)
    train, val = [torch.as_tensor(i, device=device) for i in (train, val)]
    protocol.update(posterior_channels=POSTERIOR, posterior_window_ms="[0, 500)")
    features = representations(root, manifest, checkpoints, device)
    results = {}
    for name in manifest["populations"]:
        record = report / f"{name}.json"
        meta = manifest["subjects"][name]
        folder = output / name
        folder.mkdir(exist_ok=True)
        trials = np.load(root / f"{name}_train.npy", mmap_mode="r")
        y = torch.from_numpy(trials.mean(1, dtype=np.float32)).to(device)
        test = np.load(root / f"{name}_test.npy", mmap_mode="r")
        target = test.mean(1, dtype=np.float64)
        noise = test.var(1, ddof=1, dtype=np.float64).mean(0) / test.shape[1]
        results[name] = {}
        for method in methods:
            key = "dino" if method.startswith("dino-") else method
            model, state, selection = fit(features["train"][key], y, train, val, method, 48, epochs)
            with torch.no_grad():
                x = (features["test"][key] - state["x_mean"]) / state["x_std"]
                prediction = (model(x) * state["y_std"] + state["y_mean"]).cpu().numpy()
            scores, arrays = score(prediction, target, noise, len(meta["ch_names"]))
            scores.update(posterior_scores(arrays, meta))
            results[name][method] = dict(scores, **selection)
            print(name, method, results[name][method], flush=True)
            torch.save(state, folder / f"{method}.pt")
            np.save(folder / f"{method}.npy", prediction)
            np.savez_compressed(report / f"{name}_{method}.npz", **arrays,
                                times=meta["times"], channels=meta["ch_names"])
        record.write_text(json.dumps(results[name], indent=2, allow_nan=False))

    means = {}
    for method in methods:
        means[method] = {}
        for metric in ("posterior_pearson", "posterior_pearson_nc", "pearson", "pearson_nc", "feve", "mse"):
            values = [row[method][metric] for row in results.values() if row[method][metric] is not None]
            means[method][metric] = float(np.mean(values)) if values else None
    summary = dict(protocol=protocol, mean=means, subjects=results)
    (report / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return means
