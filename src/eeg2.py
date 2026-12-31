#
# Roberto Aguero
# Created on Thu December 31 2026
# Last Modified: 2026/12/31
#

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from data.prepare_eeg2 import cache_tokens, prepare_responses
from evals import eeg2_encoding, eeg2_retrieval
from train import train


# ----------------------------------
# Shared predictor and subject-specific EEG encoders
# ----------------------------------
def pretrain(args):
    cfg = OmegaConf.load(args.config)
    cfg.eeg_data_root = str(args.data)
    cfg.checkpoint_root = str(args.output)
    cfg.seed = args.seed
    cfg.device = args.device
    cfg.neural_encoder_type = args.encoder
    if args.encoder == "cnn":
        cfg.neural_hidden_dim = 16
    if args.epochs is not None:
        cfg.epochs = args.epochs
    cfg.run_name = f"eeg2-{args.encoder}-{args.seed}"
    train(cfg)


# ----------------------------------
# Evaluate completed checkpoints on the same test images
# ----------------------------------
def evaluate(args):
    checkpoints = {}
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state["config"]
        name = f"{cfg['neural_encoder_type']}-{cfg['seed']}"
        if name in checkpoints:
            raise ValueError(f"Duplicate encoder and seed: {name}")
        checkpoints[name] = path
        del state

    args.output.mkdir(parents=True, exist_ok=False)
    if args.task == "encoding":
        return eeg2_encoding.run(args.data, checkpoints, args.output, args.device, args.epochs)

    results = {}
    for name, path in checkpoints.items():
        summary, rankings = eeg2_retrieval.evaluate(path, args.data, args.device)
        (args.output / f"{name}.json").write_text(json.dumps(summary, indent=2))
        np.savez_compressed(args.output / f"{name}.npz", **rankings)
        results[name] = summary["mean"]
    return results


# ----------------------------------
# Command line
# ----------------------------------
def main():
    parser = argparse.ArgumentParser(description="THINGS-EEG2 preparation, VC-JEPA training and within-subject evaluation.")
    commands = parser.add_subparsers(dest="task", required=True)
    prepare = commands.add_parser("prepare", help="Prepare full-channel THINGS-EEG2 responses")
    prepare.add_argument("--raw", type=Path, required=True,
                         help="Trusted directory containing image_metadata.npy and sub-01 through sub-10")
    prepare.add_argument("--output", type=Path, required=True)

    cache = commands.add_parser("cache", help="Cache frozen DINOv3 ViT-B/16 tokens")
    cache.add_argument("--images", type=Path, required=True, help="Root of the training and test images")
    cache.add_argument("--dino-repo", type=Path, required=True)
    cache.add_argument("--weights", type=Path, required=True)

    training = commands.add_parser("pretrain", help="Train on all subjects and training repetitions")
    training.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config_eeg2.yaml")
    training.add_argument("--encoder", choices=["mlp", "cnn"], default="mlp")
    training.add_argument("--seed", type=int, default=48)
    training.add_argument("--epochs", type=int)

    retrieval = commands.add_parser("retrieval", help="200-way cosine retrieval (Table 2)")
    encoding = commands.add_parser("encoding", help="Full-scalp and posterior encoding (Table 5)")
    encoding.add_argument("--epochs", type=int, default=50)
    for tool in (retrieval, encoding):
        tool.add_argument("--checkpoints", type=Path, nargs="+", required=True, help="One final.pt per encoder and seed")
    for tool in (training, retrieval, encoding):
        tool.add_argument("--output", type=Path, required=True)
    for tool in (cache, training, retrieval, encoding):
        tool.add_argument("--data", type=Path, required=True, help="Prepared EEG2 directory")
        tool.add_argument("--device", default="cuda")

    args = parser.parse_args()
    if args.task == "prepare":
        prepare_responses(args.raw, args.output)
    elif args.task == "cache":
        encoder = torch.hub.load(str(args.dino_repo), "dinov3_vitb16", source="local",
                                 weights=str(args.weights)).to(args.device).eval()
        cache_tokens(args.data, args.images, encoder, args.device)
    elif args.task == "pretrain":
        pretrain(args)
    else:
        print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
