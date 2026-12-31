#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from data.prepare_tvsd import prepare_store
from data.dino_layers import cache_layers, select_layers_cv
from evals import classification, inter_animal, tvsd
from train_decoder import train_decoder


# ----------------------------------
# One animal and region per run
# ----------------------------------
def experiment(args):
    cfg = OmegaConf.load(args.config)
    cfg.responses_path = str(args.responses)
    cfg.pretrain_responses_paths = [cfg.responses_path]
    cfg.features_path = str(args.features / "train.npz")
    cfg.val_features_path = str(args.features / "val.npz")
    cfg.device, cfg.seed = args.device, args.seed
    with np.load(args.responses) as store:
        cfg.neural_input_dim = len(store["channel_id"])
    manifest = args.responses.with_name("manifest.json")
    if manifest.exists():
        cfg.retrieval_protocol = json.loads(manifest.read_text())
    return cfg


def pretrain(args):
    from train import train

    cfg = experiment(args)
    cfg.checkpoint_root, cfg.run_name = str(args.output.parent), args.output.name
    cfg.epochs = args.epochs
    if args.additional_responses:
        cfg.pretrain_responses_paths = [cfg.responses_path] + list(map(str, args.additional_responses))
        for path in args.additional_responses:
            with np.load(path) as store:
                cfg.neural_input_dim = max(cfg.neural_input_dim, len(store["channel_id"]))
    cfg.predictor_type = args.predictor
    if args.predictor == "transformer":
        cfg.transformer_config = dict(cfg.vit_config, num_queries=4)
        del cfg.vit_config
    if args.ablation:
        cfg.loss_ablation = args.ablation
        cfg.lamb = {"full": 0.02, "prediction_only": 0., "sigreg_only": 1.}[args.ablation]
        cfg.selection_metric = "final_epoch"
    train(cfg)


# ----------------------------------
# Cache and screen DINO blocks
# ----------------------------------
def cache(args):
    from data.tvsd_dataset import TVSDDataset
    import torch

    encoder = torch.hub.load(str(args.dino_repo), "dinov3_vitb16", source="local",
                             weights=str(args.weights)).to(args.device).eval()
    kind = "pooled" if args.pooled else "tokens"
    splits = ("train", "val") if args.pooled else ("train", "val", "test")
    for split in splits:
        paths = {i: args.output / f"layer{i:02d}" / kind / f"{split}.npz" for i in args.layers}
        missing = {i: path for i, path in paths.items() if not path.exists()}
        if missing:
            data = TVSDDataset(args.responses, args.images, split)
            cache_layers(encoder, data, missing, args.pooled, device=args.device)


def select(args):
    paths = dict(zip(("V1", "V4", "IT"), args.responses))
    _, selected = select_layers_cv(args.features, paths, args.raw, args.output, args.seed,
                                   args.device, args.layers)
    (args.output / "selected.json").write_text(json.dumps(selected, indent=2))
    return selected


# ----------------------------------
# Command line
# ----------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tools = parser.add_subparsers(dest="task", required=True)

    def command(name, *paths):
        tool = tools.add_parser(name)
        tool.add_argument("--output", type=Path, required=True)
        tool.add_argument("--device", default="cuda")
        for path in paths:
            tool.add_argument("--" + path, type=Path, required=True)
        return tool

    prepare = command("prepare", "raw")
    prepare.add_argument("--reference", type=Path, help="Optional response store with existing splits")
    prepare.add_argument("--features", type=Path, help="Check alignment with an existing cache")
    prepare.add_argument("--monkey", choices=["N", "F"], required=True)
    prepare.add_argument("--region", default="ALL", help="ALL, V1, V4, IT or underscore-separated regions")
    tokens = command("cache", "responses", "images", "weights")
    tokens.add_argument("--dino-repo", type=Path, required=True, help="Local DINOv3 checkout")
    tokens.add_argument("--pooled", action="store_true")
    tokens.add_argument("--layers", type=int, nargs="+", required=True)
    cv = command("select", "features", "raw")
    cv.add_argument("--responses", type=Path, nargs=3, metavar=("V1", "V4", "IT"), required=True)
    cv.add_argument("--layers", type=int, nargs="+", default=list(range(1, 13)))
    cv.add_argument("--seed", type=int, default=60)

    training = command("pretrain", "responses", "features")
    training.add_argument("--additional-responses", type=Path, nargs="+",
                          help="Other populations for joint training, aligned by image ID")
    training.add_argument("--predictor", choices=["vit", "transformer"], default="vit")
    training.add_argument("--ablation", choices=["full", "prediction_only", "sigreg_only"])
    baseline = command("baseline", "responses", "features")
    baseline.add_argument("--method", choices=["ridge", "mlp"], required=True)
    for tool in (training, baseline):
        tool.add_argument("--config", type=Path, default=Path("config.yaml"))
        tool.add_argument("--seed", type=int, default=48)
    decoder = command("decoder", "checkpoint")
    decoder.add_argument("--method", choices=["target", "embedding", "tokens"], required=True)
    for tool in (training, baseline, decoder):
        tool.add_argument("--epochs", type=int, default=50)

    retrieval = command("retrieval", "checkpoint")
    retrieval.add_argument("--metric", choices=["cosine", "mse"], default="cosine")
    encoding = command("encoding", "checkpoint")
    encoding.add_argument("--raw", type=Path, help="THINGS_normMUA.mat for reliability-filtered scores")
    command("classification", "checkpoint")
    paired = command("inter-animal", "features", "responses-n", "responses-f")
    paired.add_argument("--region", required=True)
    paired.add_argument("--pooling", choices=["mean", "2x2"], default="mean")
    paired.add_argument("--seed", type=int, default=48)
    paired.add_argument("--bootstraps", type=int, default=1000)
    args = parser.parse_args()

    if args.task == "prepare":
        return prepare_store(args.raw, args.reference, args.features, args.output, args.monkey, args.region)
    if args.task == "cache":
        return cache(args)
    if args.task == "select":
        return select(args)
    if args.task == "pretrain":
        return pretrain(args)
    if args.task in ("baseline", "decoder"):
        config = experiment(args) if args.task == "baseline" else None
        return train_decoder(config, args.output, args.method, getattr(args, "checkpoint", None),
                             args.epochs, args.device)
    if args.task == "inter-animal":
        return inter_animal.evaluate(args.features, args.responses_n, args.responses_f, args.output,
                                     args.region, args.seed, args.bootstraps, args.pooling)
    if args.task == "classification":
        return classification.run_classification(args.checkpoint, args.output, args.device)
    return tvsd.evaluate(args.checkpoint, args.task, args.output, args.device,
                         getattr(args, "metric", "cosine"), getattr(args, "raw", None))


if __name__ == "__main__":
    result = main()
    if result is not None:
        print(result)
