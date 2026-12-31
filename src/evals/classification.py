#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ----------------------------------
# Audit concepts across splits
# ----------------------------------
def concept_labels(image_ids):
    labels = []
    for name in image_ids:
        parts = str(name).replace("\\", "/").split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"Expected concept/image filename, got {name}")
        labels.append(parts[0])
    return np.asarray(labels)


def cache_metadata(path):
    with np.load(path, allow_pickle=False) as data:
        if not bool(data["include_global_token"]):
            raise ValueError("Classification requires the cache with global and patch tokens")
        return {"image_id": data["image_id"].copy(),
                "feature_file": str(data["feature_file"].item())}


def audit_splits(ids):
    """Use test identities only to audit separation and training-label coverage."""
    sets = {split: set(names.tolist()) for split, names in ids.items()}
    for split, names in ids.items():
        if len(sets[split]) != len(names):
            raise ValueError(f"Duplicate image identities in {split}")
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[first] & sets[second]:
            raise ValueError(f"Image overlap between {first} and {second}")
    labels = {split: concept_labels(names) for split, names in ids.items()}
    classes = sorted(set(labels["train"].tolist()))
    lookup = {name: index for index, name in enumerate(classes)}
    for split in ("val", "test"):
        missing = sorted(set(labels[split]) - set(classes))
        if missing:
            raise ValueError(f"{split} concepts absent from classifier training: {missing}")
    targets = {split: np.asarray([lookup[name] for name in names], dtype=np.int64)
               for split, names in labels.items()}
    counts = {split: {"images": len(names), "concepts": len(set(names.tolist()))}
              for split, names in labels.items()}
    return classes, targets, counts


def load_predictor(checkpoint, device):
    cfg = checkpoint.get("predictor_config", checkpoint["config"])
    from models.predictor import build_predictor

    model = build_predictor(cfg)
    model.load_state_dict(checkpoint["predictor"])
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def extract_embeddings(predictor, cache_path, device, batch_size=128):
    cache_path = Path(cache_path)
    metadata = cache_metadata(cache_path)
    tokens = np.load(cache_path.parent / metadata["feature_file"], mmap_mode="r")
    if tokens.ndim != 3 or len(tokens) != len(metadata["image_id"]):
        raise ValueError("Token cache dimensions do not match image identities")
    jepa, dino = [], []
    for start in range(0, len(tokens), batch_size):
        batch = torch.from_numpy(np.array(tokens[start:start + batch_size], dtype=np.float32)).to(device)
        jepa.append(predictor(batch).cpu().numpy())
        dino.append(batch[:, 0].cpu().numpy())
    return {"vc_jepa": np.concatenate(jepa), "dino_global": np.concatenate(dino)}


# ----------------------------------
# Fit validation-selected linear probes
# ----------------------------------
def fit_probe(train_x, train_y, val_x, val_y, num_classes, output, device="cuda",
              epochs=100, patience=15, lr=0.01, batch_size=256, seed=48,
              l2_values=(0., 1e-5, 1e-3)):
    """Choose L2 and epoch using validation cross-entropy, without test inputs."""
    if epochs < 1 or patience < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Epochs, patience, batch size and learning rate must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_x = torch.as_tensor(train_x, dtype=torch.float32, device=device).clone()
    val_x = torch.as_tensor(val_x, dtype=torch.float32, device=device).clone()
    train_y = torch.as_tensor(train_y, dtype=torch.long, device=device)
    val_y = torch.as_tensor(val_y, dtype=torch.long, device=device)
    mean, std = train_x.mean(0), train_x.std(0, correction=0)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    train_x, val_x = (train_x - mean) / std, (val_x - mean) / std
    best_val = float("inf")
    with (output / "search.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["l2", "epoch", "train_cross_entropy_online", "val_cross_entropy", "val_top1"])
        for l2 in l2_values:
            generator = torch.Generator().manual_seed(seed)
            head = nn.Linear(train_x.shape[1], num_classes).to(device)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            optimizer = torch.optim.Adam(head.parameters(), lr=lr)
            candidate_best, stale = float("inf"), 0
            for epoch in range(1, epochs + 1):
                order = torch.randperm(len(train_x), generator=generator).to(device)
                train_loss = 0.
                for rows in order.split(batch_size):
                    ce = F.cross_entropy(head(train_x[rows]), train_y[rows])
                    loss = ce + 0.5 * l2 * head.weight.square().sum()
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite classification objective")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_loss += ce.detach().item() * len(rows)
                with torch.inference_mode():
                    logits = head(val_x)
                    val_loss = F.cross_entropy(logits, val_y).item()
                    val_top1 = (logits.argmax(1) == val_y).float().mean().item()
                writer.writerow([l2, epoch, train_loss / len(train_x), val_loss, val_top1])
                stream.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({"head": {key: value.detach().cpu().clone()
                                         for key, value in head.state_dict().items()},
                                "mean": mean.cpu(), "std": std.cpu(),
                                "l2": l2, "epoch": epoch, "val_cross_entropy": val_loss,
                                "val_top1": val_top1, "input_dim": train_x.shape[1],
                                "num_classes": num_classes, "seed": seed}, output / "best.pt")
                if val_loss < candidate_best:
                    candidate_best, stale = val_loss, 0
                else:
                    stale += 1
                if epoch == 1 or epoch % 10 == 0:
                    print(f"{output.name}: L2={l2:g}, epoch={epoch}, val CE={val_loss:.4f}, "
                          f"val top-1={val_top1:.3f}", flush=True)
                if stale >= patience:
                    break
    return torch.load(output / "best.pt", map_location="cpu", weights_only=True)


@torch.inference_mode()
def probe_logits(probe, features):
    x = torch.as_tensor(features, dtype=torch.float32)
    return F.linear((x - probe["mean"]) / probe["std"],
                    probe["head"]["weight"], probe["head"]["bias"])


def save_test_results(output, logits, targets, image_ids, classes):
    output = Path(output)
    targets = torch.as_tensor(targets, dtype=torch.long)
    order = torch.argsort(logits, dim=1, descending=True, stable=True)
    ranks = (order == targets[:, None]).long().argmax(1) + 1
    k = min(5, len(classes))
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "true_label", "predicted_label", "true_rank", "top5_labels"])
        for name, target, ranked, rank in zip(image_ids, targets.tolist(), order.tolist(), ranks.tolist()):
            writer.writerow([str(name), classes[target], classes[ranked[0]], rank,
                             "|".join(classes[index] for index in ranked[:k])])
    np.savez_compressed(output / "test_logits.npz", logits=logits.numpy(),
                        image_id=image_ids, target=targets.numpy(), classes=np.asarray(classes))
    return {"top_1_accuracy": (ranks == 1).float().mean().item(),
            "top_5_accuracy": (ranks <= k).float().mean().item(), "top_5_k": k,
            "cross_entropy": F.cross_entropy(logits, targets).item(),
            "chance_top_1": 1 / len(classes), "chance_top_5": k / len(classes)}


# ----------------------------------
# Score held-out images
# ----------------------------------
def run_classification(checkpoint_path, output, device="cuda", **probe_options):
    probe_options = {"epochs": 100, "patience": 15, "lr": 0.01, "batch_size": 256,
                     "seed": 48, "l2_values": (0., 1e-5, 1e-3), **probe_options}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    cache_path = Path(cfg["features_path"])
    metadata = {split: cache_metadata(cache_path.with_name(f"{split}.npz"))
                for split in ("train", "val", "test")}
    ids = {split: value["image_id"] for split, value in metadata.items()}
    classes, targets, counts = audit_splits(ids)
    predictor = load_predictor(checkpoint, device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"checkpoint": str(checkpoint_path), "pretrain_seed": cfg.get("seed"),
                "pretrain_epoch": checkpoint.get("epoch"), "branch": "image",
                "classes": classes, "num_classes": len(classes), "splits": counts,
                "label_source": "THINGS concept folder in the cached image identity",
                "feature_cache": str(cache_path.parent),
                "training": "Frozen DINO and JEPA predictor; linear softmax heads only",
                "normalization": "Feature-wise mean/std fitted on classifier training images only",
                "selection": "Minimum validation cross-entropy over L2 and epoch, separately per representation",
                "regularization": "Cross-entropy + 0.5 * L2 * sum(weight ** 2); bias unpenalized",
                "probe_options": probe_options,
                "scope": "Existing TVSD image splits; validation also used for JEPA checkpoint selection. "
                         "Official 100-image test set has limited concept coverage and has been used "
                         "for previous retrieval experiments; this is exploratory classification."}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    train = extract_embeddings(predictor, cache_path.with_name("train.npz"), device)
    val = extract_embeddings(predictor, cache_path.with_name("val.npz"), device)
    probes = {}
    for name in ("dino_global", "vc_jepa"):
        probes[name] = fit_probe(train[name], targets["train"], val[name], targets["val"],
                                 len(classes), output / name, device=device, **probe_options)
    del train, val
    # Neither representation's test features are read until both heads have been selected.
    test = extract_embeddings(predictor, cache_path.with_name("test.npz"), device)
    results = {}
    for name, probe in probes.items():
        results[name] = {"feature_dim": probe["input_dim"], "selected_l2": probe["l2"],
                         "selected_epoch": probe["epoch"],
                         "val_cross_entropy": probe["val_cross_entropy"],
                         "val_top1": probe["val_top1"],
                         **save_test_results(output / name, probe_logits(probe, test[name]),
                                             targets["test"], ids["test"], classes)}
    summary = {"checkpoint": str(checkpoint_path), "num_classes": len(classes),
               "splits": counts, "results": results, "scope": protocol["scope"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["representation", *next(iter(results.values())).keys()])
        writer.writeheader()
        writer.writerows({"representation": name, **result} for name, result in results.items())
    return summary