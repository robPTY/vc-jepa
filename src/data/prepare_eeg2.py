#
# Roberto Aguero
# Created on Thu December 31 2026
# Last Modified: 2026/12/31
#

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.tvsd_dataset import make_dino_transform

# ----------------------------------
# Image identities and training statistics
# ----------------------------------
def image_key(path):
    # Dataset folder prefixes differ; original THINGS filenames identify stimuli.
    return str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()


def save_activity(output, name, values, statistics):
    np.save(output / f"{name}_train.npy", values)
    flattened = values.reshape(-1, values.shape[-1])
    mean = flattened.mean(0, dtype=np.float64).astype(np.float32)
    std = flattened.std(0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    statistics[f"{name}_mean"], statistics[f"{name}_std"] = mean, std


# ----------------------------------
# Full-channel EEG without the stimulus event channel
# ----------------------------------
def prepare_eeg_training(store, num_images=16540):
    values = store["preprocessed_eeg_data"]
    names, times = list(map(str, store["ch_names"])), np.asarray(store["times"])
    if values.ndim != 4 or values.shape[:2] != (num_images, 4):
        raise ValueError(f"Unexpected EEG image/repetition dimensions: {values.shape}")
    if values.shape[2:] != (len(names), len(times)):
        raise ValueError("EEG channel/time metadata does not match activity")
    channels = [index for index, name in enumerate(names) if name.lower() != "stim"]
    if len(channels) != 63 or len(set(names)) != len(names):
        raise ValueError("Expected 63 uniquely named EEG channels after excluding stim")
    # The event channel can encode stimulus identity; it must never reach the encoder.
    selected = values[:, :, channels].astype(np.float32)
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite EEG training responses")
    metadata = {"ch_names": [names[index] for index in channels], "times": times.tolist(),
                "source_shape": list(values.shape), "shape": list(selected.shape),
                "excluded_channels": [name for name in names if name.lower() == "stim"]}
    return selected.reshape(num_images, 4, -1), metadata


def select_test(store, training_metadata, num_images):
    values = store["preprocessed_eeg_data"]
    names = list(map(str, store["ch_names"]))
    channels = [i for i, name in enumerate(names) if name.lower() != "stim"]
    if values.ndim != 4 or values.shape[:2] != (num_images, 80):
        raise ValueError(f"Unexpected EEG test shape: {values.shape}")
    np.testing.assert_array_equal([names[i] for i in channels], training_metadata["ch_names"])
    np.testing.assert_array_equal(store["times"], training_metadata["times"])
    if values.shape[2:] != (len(names), len(store["times"])):
        raise ValueError("Test channel/time dimensions do not match metadata")
    selected = values[:, :, channels].astype(np.float32)
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite EEG test responses")
    return selected.reshape(num_images, values.shape[1], -1)


# ----------------------------------
# Official image order shared across subjects
# ----------------------------------
def prepare_responses(eeg_root, output):
    eeg_root, output = Path(eeg_root), Path(output)
    marker = output / "responses_manifest.json"
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Prepared EEG2 dataset already exists: {output}")
    metadata = np.load(eeg_root / "image_metadata.npy", allow_pickle=True).item()
    ids = {split: list(map(image_key, metadata[f"{split}_img_files"])) for split in ("train", "test")}
    if len(ids["train"]) != 16540 or len(ids["test"]) != 200:
        raise ValueError("Expected official 16540 train / 200 test images")
    if any(len(set(names)) != len(names) for names in ids.values()) or set(ids["train"]) & set(ids["test"]):
        raise ValueError("EEG2 image identities must be unique and disjoint")
    output.mkdir(parents=True, exist_ok=True)
    for split, names in ids.items():
        np.save(output / f"{split}_image_ids.npy", np.asarray(names))
    statistics, subjects = {}, {}
    for subject in range(1, 11):
        name = f"eeg-sub-{subject:02}"
        print(f"Preparing {name}", flush=True)
        store = np.load(eeg_root / f"sub-{subject:02}/preprocessed_eeg_training.npy", allow_pickle=True).item()
        values, description = prepare_eeg_training(store, len(ids["train"]))
        del store
        if subjects:
            np.testing.assert_array_equal(description["ch_names"], subjects["eeg-sub-01"]["ch_names"])
            np.testing.assert_array_equal(description["times"], subjects["eeg-sub-01"]["times"])
        save_activity(output, name, values, statistics)
        del values
        store = np.load(eeg_root / f"sub-{subject:02}/preprocessed_eeg_test.npy", allow_pickle=True).item()
        values = select_test(store, description, len(ids["test"]))
        np.save(output / f"{name}_test.npy", values)
        description["test_repetitions"] = values.shape[1]
        subjects[name] = description
        del values, store
    np.savez(output / "statistics.npz", **statistics)
    manifest = {"populations": list(subjects), "subjects": subjects,
                "train_images": len(ids["train"]), "test_images": len(ids["test"]),
                "normalization": "Per-subject feature mean/std fitted only on all training repetitions",
                "sampling": "Every subject/image/repetition once per epoch",
                "selection": "Fixed final epoch; no test selection",
                "training_data": "THINGS-EEG2 only; no MUA responses or pretrained JEPA weights",
                "image_features": "Frozen pretrained DINOv3 ViT-B/16, 256px, global + patch tokens",
                "eeg_source": "Full-channel SUPA-EEG mirror, stim removed; native times retained"}
    marker.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ----------------------------------
# Frozen DINOv3 tokens in EEG stimulus order
# ----------------------------------
@torch.inference_mode()
def cache_tokens(root, images, encoder, device, batch_size=32):
    if (root / "manifest.json").exists():
        raise FileExistsError(f"EEG2 tokens already cached: {root}")
    manifest = (root / "responses_manifest.json").read_text()
    transform = make_dino_transform()
    paths = {}
    for path in images.rglob("*"):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            key = image_key(path)
            if key in paths:
                raise ValueError(f"Duplicate stimulus filename: {key}")
            paths[key] = path

    for split in ("train", "test"):
        ids = np.load(root / f"{split}_image_ids.npy")
        missing = set(ids) - paths.keys()
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} {split} images, including {min(missing)}")
        tokens = np.lib.format.open_memmap(root / f"{split}.npy", mode="w+", dtype=np.float16,
                                          shape=(len(ids), 257, 768))
        for start in range(0, len(ids), batch_size):
            batch = []
            for name in ids[start:start + batch_size]:
                with Image.open(paths[name]) as image:
                    batch.append(transform(image.convert("RGB")))
            features = encoder.forward_features(torch.stack(batch).to(device))
            values = torch.cat((features["x_norm_clstoken"].unsqueeze(1),
                                features["x_norm_patchtokens"]), dim=1)
            tokens[start:start + len(batch)] = values.cpu().half().numpy()
        tokens.flush()
    (root / "manifest.json").write_text(manifest, encoding="utf-8")
