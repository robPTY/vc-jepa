#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import csv
import json
from pathlib import Path

import numpy as np


ALPHAS = (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1., 10., 100.)


# ----------------------------------
# Ridge probes
# ----------------------------------
def pearson(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    denominator = np.sqrt((x * x).sum(0) * (y * y).sum(0))
    return np.divide((x * y).sum(0), denominator,
                     out=np.full(x.shape[1], np.nan), where=denominator > 0)


def fit_ridge(x, y, alpha):
    mean, std = x.mean(0), x.std(0)
    std = np.where(std > 1e-6, std, 1.)
    z = (x - mean) / std
    bias = y.mean(0)
    eigenvalues, basis = np.linalg.eigh(z.T @ z / len(z))
    rhs = basis.T @ (z.T @ (y - bias) / len(z))
    weights = (basis @ (rhs / (np.maximum(eigenvalues, 0)[:, None] + alpha))) / std[:, None]
    return weights, bias - mean @ weights


def select_ridge(x, y, vx, vy):
    # One decomposition for the entire regularization search.
    mean, std = x.mean(0), x.std(0)
    std = np.where(std > 1e-6, std, 1.)
    z = (x - mean) / std
    eigenvalues, basis = np.linalg.eigh(z.T @ z / len(z))
    rhs = basis.T @ (z.T @ (y - y.mean(0)) / len(z))
    projected = ((vx - mean) / std) @ basis
    scores = [float(np.nanmedian(pearson(
        projected @ (rhs / (np.maximum(eigenvalues, 0)[:, None] + a)) + y.mean(0), vy)))
        for a in ALPHAS]
    return ALPHAS[int(np.nanargmax(scores))], scores


def pool_features(batch, pooling):
    if pooling == "mean":
        patches = batch[:, 1:].mean(1)
    elif pooling == "2x2":
        side = int((batch.shape[1] - 1) ** 0.5)
        if side * side != batch.shape[1] - 1:
            raise ValueError("Patch tokens must form a square grid")
        grid = batch[:, 1:].reshape(len(batch), side, side, batch.shape[-1])
        # Match adaptive_avg_pool2d(..., (2, 2)).flatten(1): channel, row, column.
        cells = [grid[:, i * side // 2:((i + 1) * side + 1) // 2,
                      j * side // 2:((j + 1) * side + 1) // 2].mean((1, 2))
                 for i in range(2) for j in range(2)]
        patches = np.stack(cells, axis=-1).reshape(len(batch), -1)
    else:
        raise ValueError(f"Unknown pooling: {pooling}")
    return np.concatenate((batch[:, 0], patches), axis=1)


def load_features(directory, split, pooling="mean"):
    path = Path(directory) / f"{split}.npz"
    with np.load(path, allow_pickle=False) as store:
        ids = store["image_id"].astype(str)
        values = (np.load(path.parent / str(store["feature_file"].item()), mmap_mode="r")
                  if "feature_file" in store else store["features"])
        if values.ndim == 2:
            if pooling != "mean":
                raise ValueError("Spatial pooling requires full token caches")
            return np.asarray(values, dtype=np.float64), ids
        if not bool(store["include_global_token"].item()):
            raise ValueError("Use a cache containing CLS plus patch tokens")
        # Pool in batches to avoid expanding the fp16 cache.
        pooled = np.empty((len(values), (5 if pooling == "2x2" else 2) * values.shape[-1]), dtype=np.float64)
        for start in range(0, len(values), 128):
            batch = np.asarray(values[start:start + 128], dtype=np.float32)
            pooled[start:start + len(batch)] = pool_features(batch, pooling)
        return pooled, ids


def load_responses(path, ids):
    with np.load(path, allow_pickle=False) as store:
        names = store["image_id"].astype(str)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate response image IDs: {path}")
        lookup = {name: i for i, name in enumerate(names)}
        activity = {}
        for split, images in ids.items():
            rows = [lookup[name] for name in images]
            np.testing.assert_array_equal(store["split"][rows], np.full(len(rows), split))
            activity[split] = store["activity"][rows].astype(np.float64)
        test_lookup = {name: i for i, name in enumerate(names[store["split"] == "test"])}
        reps = store["test_repetitions"][:, [test_lookup[name] for name in ids["test"]]].astype(np.float64)
        np.testing.assert_allclose(reps.mean(0), activity["test"], atol=1e-6, rtol=1e-5)
        return activity, reps, store["channel_id"].copy()


def reliability(means, mean_noise):
    variance = means.var(0, ddof=1)
    return np.divide(variance - mean_noise.mean(0), variance,
                     out=np.full(means.shape[1], np.nan), where=variance > 0)


def score(predicted, target, prediction_noise, target_noise, rows):
    p, t = predicted[rows], target[rows]
    raw = pearson(p, t)
    rp = reliability(p, prediction_noise[rows])
    rt = reliability(t, target_noise[rows])
    valid = (rp > 0) & (rt > 0)
    corrected = np.divide(raw, np.sqrt(np.maximum(rp * rt, 0)),
                          out=np.full_like(raw, np.nan), where=valid)
    return raw, corrected, rp, rt


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------
# Paired bootstrap over held-out images
# ----------------------------------
def evaluate(features, responses_n, responses_f, output, region="IT", seed=48, bootstraps=1000, pooling="mean"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    loaded = {split: load_features(features, split, pooling) for split in ("train", "val", "test")}
    x = {split: value[0] for split, value in loaded.items()}
    ids = {split: value[1] for split, value in loaded.items()}
    for split, names in ids.items():
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate feature IDs in {split}")
        for other in ids:
            if other != split and set(names) & set(ids[other]):
                raise ValueError(f"Overlapping image identities: {split}, {other}")
    stores = {"N": load_responses(responses_n, ids), "F": load_responses(responses_f, ids)}
    summaries, channels, searches, gaps = [], [], [], []
    rng = np.random.default_rng(seed)
    bootstrap_rows = rng.integers(len(ids["test"]), size=(bootstraps, len(ids["test"])))
    for target_name, source_name in (("N", "F"), ("F", "N")):
        target, repeats, channel_ids = stores[target_name]
        target_noise = repeats.var(0, ddof=1) / len(repeats)
        comparisons = {}
        for label, source in ((source_name, stores[source_name][0]), ("DINO", x)):
            alpha, search = select_ridge(source["train"], target["train"], source["val"], target["val"])
            searches.extend({"source": label, "target": target_name, "alpha": a, "val_median_r": s}
                            for a, s in zip(ALPHAS, search))
            weights, bias = fit_ridge(np.concatenate((source["train"], source["val"])),
                                      np.concatenate((target["train"], target["val"])), alpha)
            predicted = source["test"] @ weights + bias
            prediction_noise = np.zeros_like(predicted)
            if label != "DINO":
                source_repeats = stores[source_name][1]
                mapped = source_repeats @ weights
                prediction_noise = mapped.var(0, ddof=1) / len(mapped)
            comparisons[label] = (predicted, prediction_noise)
            np.savez_compressed(output / f"{label}_to_{target_name}.npz", image_id=ids["test"],
                                channel_id=channel_ids, predicted=predicted, responses=target["test"],
                                prediction_noise=prediction_noise, target_noise=target_noise,
                                weights=weights, bias=bias, alpha=alpha)
            print(f"{region}: {label} -> {target_name}, alpha={alpha}", flush=True)
        scored = {label: score(p, target["test"], noise, target_noise, np.arange(len(ids["test"])))
                  for label, (p, noise) in comparisons.items()}
        # Compare exactly the same target channels; never clip corrected correlations.
        valid = np.logical_and.reduce([np.isfinite(value[1]) for value in scored.values()])
        if not valid.any():
            raise ValueError("No target channels have positive estimated signal variance in both comparisons")
        boot = {label: np.full((bootstraps, 2), np.nan) for label in comparisons}
        for b, rows in enumerate(bootstrap_rows):
            values = {label: score(p, target["test"], noise, target_noise, rows)
                      for label, (p, noise) in comparisons.items()}
            paired = valid & np.logical_and.reduce([np.isfinite(v[1]) for v in values.values()])
            for label, value in values.items():
                boot[label][b, 0] = np.nanmedian(value[0])
                if paired.any():
                    boot[label][b, 1] = np.median(value[1][paired])
        for label, (raw, corrected, rp, rt) in scored.items():
            for j, metric in enumerate(("raw", "test_noise_corrected")):
                value = np.nanmedian(raw) if j == 0 else np.median(corrected[valid])
                low, high = np.nanpercentile(boot[label][:, j], [2.5, 97.5])
                summaries.append(dict(region=region, source=label, target=target_name, metric=metric,
                                      median_r=value, ci_low=low, ci_high=high,
                                      channels=len(raw) if j == 0 else int(valid.sum())))
            channels.extend(dict(region=region, source=label, target=target_name, channel_id=int(c),
                                 raw_r=raw[i], corrected_r=corrected[i], prediction_reliability=rp[i],
                                 target_reliability=rt[i], included_corrected=bool(valid[i]))
                            for i, c in enumerate(channel_ids))
        for j, metric in enumerate(("raw", "test_noise_corrected")):
            delta = boot["DINO"][:, j] - boot[source_name][:, j]
            low, high = np.nanpercentile(delta, [2.5, 97.5])
            a, b = scored["DINO"][j], scored[source_name][j]
            gap = np.nanmedian(a) - np.nanmedian(b) if j == 0 else np.median(a[valid]) - np.median(b[valid])
            gaps.append(dict(region=region, target=target_name, metric=metric, dino_minus_animal=gap,
                             ci_low=low, ci_high=high, valid_bootstraps=int(np.isfinite(delta).sum())))
    for name, rows in (("summary", summaries), ("channels", channels), ("ridge_search", searches), ("gaps", gaps)):
        write_csv(output / f"{name}.csv", rows)
    (output / "method.json").write_text(json.dumps(dict(
        features=str(features), responses_n=str(responses_n), responses_f=str(responses_f), region=region,
        seed=seed, bootstraps=bootstraps, alphas=ALPHAS,
        feature_pooling="CLS + 2x2 adaptive average-pooled patches" if pooling == "2x2" else "2D cache unchanged; 3D cache: CLS + mean patches",
        fitting="Standardize inputs on train, select alpha by median validation Pearson, refit train+val",
        correction="r / sqrt(prediction reliability * target reliability); reliability = 1 - repeat-mean noise / sample variance",
        limitation="Conditional on fitted maps. Does not correct noisy training or mapping estimation uncertainty; not a full NeuroAI Turing test.",
        uncertainty="Paired image bootstrap, recomputing repeat-based reliability; conditional on observed trials and two animals",
        selection="Raw: all finite channels. Corrected: common positive-signal channels; no clipping",
        split_sizes={key: len(value) for key, value in ids.items()}), indent=2), encoding="utf-8")