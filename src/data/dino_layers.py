#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tqdm


ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1., 10., 100., 1000.)


# ----------------------------------
# Cache pooled or full DINO tokens
# ----------------------------------
def pool_tokens(patches, cls):
    """CLS plus a 2x2 patch grid preserves coarse spatial information for the screen."""
    side = int(patches.shape[1] ** 0.5)
    grid = patches.transpose(1, 2).reshape(len(patches), patches.shape[-1], side, side)
    grid = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(1)
    return torch.cat((cls, grid), dim=1)


def cache_layers(encoder, dataset, outputs, pooled=False, batch_size=32, device="cuda"):
    """Write several depths in one forward pass, using the existing cache file format."""
    outputs = {layer: Path(path) for layer, path in sorted(outputs.items())}
    caches = {}
    offset = 0
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4 if device == "cuda" else 0,
                        pin_memory=device == "cuda")
    for batch in tqdm.tqdm(loader, desc="DINO layers"):
        with torch.inference_mode():
            features = encoder.get_intermediate_layers(
                batch["image"].to(device), n=[layer - 1 for layer in outputs],
                return_class_token=True, norm=True,
            )
            for layer, (patches, cls) in zip(outputs, features):
                values = pool_tokens(patches, cls) if pooled else torch.cat((cls[:, None], patches), dim=1)
                values = values.to(device="cpu", dtype=torch.float16).numpy()
                if offset == 0:
                    outputs[layer].parent.mkdir(parents=True, exist_ok=True)
                    caches[layer] = np.lib.format.open_memmap(
                        outputs[layer].with_suffix(".npy"), mode="w+", dtype=np.float16,
                        shape=(len(dataset), *values.shape[1:]),
                    )
                caches[layer][offset:offset + len(values)] = values
        offset += len(batch["image"])
    for layer, path in outputs.items():
        caches[layer].flush()
        np.savez(path, feature_file=path.with_suffix(".npy").name,
                 image_id=dataset.image_ids, response_index=dataset.response_indices,
                 split=np.full(len(dataset), path.stem), layer=layer,
                 include_global_token=True, pooling="cls+2x2" if pooled else "none")


def load_features(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as store:
        features = np.load(path.parent / str(store["feature_file"].item()), mmap_mode="r")
        return features, store["image_id"].copy()


# ----------------------------------
# Select ridge penalty inside each fold
# ----------------------------------
def nested_ridge_search(features, targets, folds=5, seed=60, alphas=ALPHAS, device="cuda"):
    """Outer-fold Pearson; choose regional alpha by analytic leave-one-out MSE."""
    indices = np.random.default_rng(seed).permutation(len(features))
    partitions = np.array_split(indices, folds)
    results = []
    for fold, val_indices in enumerate(partitions):
        train_indices = np.concatenate([part for i, part in enumerate(partitions) if i != fold])
        x = torch.tensor(features[train_indices], dtype=torch.float64, device=device)
        v = torch.tensor(features[val_indices], dtype=torch.float64, device=device)
        mean, std = x.mean(0), x.std(0, correction=0)
        std = torch.where(std < 1e-6, 1., std)
        x, v = (x - mean) / std, (v - mean) / std
        n = len(x)
        eigenvalues, basis = torch.linalg.eigh(x.T @ x / n)
        eigenvalues = eigenvalues.clamp_min(0)
        z, projected_val = x @ basis, v @ basis
        # The intercept contributes 1/n to the ridge hat diagonal.
        leverage = [1 / n + z.square() @ (1 / (eigenvalues + alpha)) / n for alpha in alphas]
        for region, (responses, ceiling) in targets.items():
            y = torch.tensor(responses[train_indices], dtype=torch.float64, device=device)
            target = torch.tensor(responses[val_indices], dtype=torch.float64, device=device)
            bias, scale = y.mean(0), y.std(0, correction=0)
            scale = torch.where(scale < 1e-6, 1., scale)
            y, target = (y - bias) / scale, (target - bias) / scale
            rhs = z.T @ y / n
            loo = []
            for alpha, hat in zip(alphas, leverage):
                residual = (y - z @ (rhs / (eigenvalues[:, None] + alpha))) / (1 - hat[:, None])
                loo.append(residual.square().mean().item())
            best = int(np.argmin(loo))
            predicted = projected_val @ (rhs / (eigenvalues[:, None] + alphas[best]))
            a, b = predicted - predicted.mean(0), target - target.mean(0)
            r = (a * b).sum(0) / (a.square().sum(0) * b.square().sum(0)).sqrt()
            nc = torch.tensor(ceiling, dtype=r.dtype, device=device)
            results.append({"fold": fold, "region": region, "alpha": alphas[best],
                            "loo_mse": loo[best], "val_pearson": r.nanmean().item(),
                            "val_pearson_nc": (r / nc).nanmean().item(),
                            "val_mse": (predicted - target).square().mean().item()})
        print(f"Completed outer fold {fold + 1}/{folds}", flush=True)
    return results


# ----------------------------------
# Select one depth per region
# ----------------------------------
def select_layers_cv(cache_root, response_paths, raw_path, progress, seed=60, device="cuda",
                     layers=tuple(range(1, 13))):
    """Fit on non-test images. Use published reliability and test-repeat ceilings for scoring."""
    import h5py
    from evals.metrics import correlation_ceiling

    progress = Path(progress)
    progress.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw_path, "r") as raw:
        published_reliability = np.asarray(raw["reliab"], dtype=np.float64).mean(0)
    rows = []
    reference_ids = None
    for layer in layers:
        saved = progress / f"layer{layer:02d}.json"
        directory = Path(cache_root) / f"layer{layer:02d}/pooled"
        train_x, train_ids = load_features(directory / "train.npz")
        val_x, val_ids = load_features(directory / "val.npz")
        ids = np.concatenate((train_ids, val_ids))
        if reference_ids is not None:
            np.testing.assert_array_equal(ids, reference_ids)
        reference_ids = ids
        targets = {}
        for region, path in response_paths.items():
            with np.load(path, allow_pickle=False) as store:
                lookup = {str(name): i for i, name in enumerate(store["image_id"])}
                order = np.asarray([lookup[str(name)] for name in ids])
                np.testing.assert_array_equal(np.sort(order), np.flatnonzero(store["split"] != "test"))
                mask = published_reliability[store["channel_id"] - 1] >= 0.1
                targets[region] = (store["activity"][order][:, mask],
                                   correlation_ceiling(store["test_repetitions"][:, :, mask]))
        features = np.concatenate((train_x, val_x))
        print(f"Nested CV: layer {layer}, {len(ids)} images", flush=True)
        layer_rows = [{"layer": layer, **row} for row in
                      nested_ridge_search(features, targets, seed=seed, device=device)]
        saved.write_text(json.dumps(layer_rows, indent=2))
        rows.extend(layer_rows)
    selected = {}
    for region in response_paths:
        candidates = []
        for layer in layers:
            scores = [row for row in rows if row["region"] == region and row["layer"] == layer]
            candidates.append({"layer": layer, "region": region,
                               "val_pearson": float(np.mean([r["val_pearson"] for r in scores])),
                               "val_pearson_nc": float(np.mean([r["val_pearson_nc"] for r in scores])),
                               "fold_alphas": [r["alpha"] for r in scores]})
        selected[region] = max(candidates, key=lambda row: row["val_pearson_nc"])
    return rows, selected