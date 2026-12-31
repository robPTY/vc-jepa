#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import json
from contextlib import ExitStack
from pathlib import Path

import hydra
import torch
import tqdm
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from data.cached_tvsd import CachedTVSDDataset
from models.neural_enc import NeuralEncoder
from models.predictor import build_predictor
from utils.ssl_losses import SIGReg


def train(cfg: DictConfig, checkpoint_callback=None):
    with ExitStack() as stack:
        _train(cfg, checkpoint_callback, stack)


def _train(cfg, checkpoint_callback, stack):
    torch.manual_seed(cfg.seed)

    # ----------------------------------
    # Checkpoint configs
    # ----------------------------------
    checkpoint_dir = Path(cfg.get("checkpoint_root", "/checkpoints")) / cfg.run_name
    resume = cfg.get("resume", False)
    checkpoint_dir.mkdir(parents=True, exist_ok=resume)
    final_epoch = cfg.get("selection_metric") == "final_epoch"
    checkpoint_path = checkpoint_dir / ("final.pt" if final_epoch else "best.pt")
    last_path = checkpoint_dir / "last.pt"
    resume_path = last_path if last_path.is_file() else checkpoint_path
    checkpoint = None
    if resume and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        cfg = OmegaConf.merge(checkpoint["config"], {"resume": True, "wandb": cfg.get("wandb", {})})
    print(f"Checkpoint: {checkpoint_path}")
    best_val = float("inf")

    # ----------------------------------
    # Datasets and dataloaders
    # ----------------------------------
    if cfg.get("dataset") == "eeg2":
        from data.eeg2_dataset import EEG2Dataset

        train_ds = EEG2Dataset(cfg)
        cfg.pretraining_protocol = train_ds.manifest
        width = train_ds.width
    else:
        train_ds = CachedTVSDDataset(
            cfg, expected_split="train",
            response_paths=cfg.pretrain_responses_paths,
            response_width=cfg.neural_input_dim,
        )
        width = train_ds.responses.shape[-1]
    val_ds = None if final_epoch else CachedTVSDDataset(
        cfg,
        expected_split="val",
        response_paths=cfg.pretrain_responses_paths,
        response_width=cfg.neural_input_dim,
    )
    train = DataLoader(
        dataset=train_ds,
        batch_size=cfg.bs,
        shuffle=True,
        drop_last=len(train_ds) >= cfg.bs
    )
    val = [] if final_epoch else DataLoader(val_ds, batch_size=cfg.bs)

    # ----------------------------------
    # Models and loss
    # ----------------------------------
    neur_enc = NeuralEncoder(
        num_channels=width,
        architecture=cfg.get("neural_encoder_type", "mlp"),
        hidden_dim=cfg.neural_hidden_dim,
        embedding_dim=cfg.embedding_dim,
        population_channels=train_ds.population_channels if cfg.get("population_specific", False) else None,
    ).to(cfg.device)

    key = f"{cfg.predictor_type}_config"
    cfg[key] = {
        **cfg[key],
        "input_dim": train_ds.features.shape[-1],
        "num_patches": train_ds.features.shape[1] - int(cfg[key].get("include_global_token", False)),
        "hidden_dim": cfg.predictor_hidden_dim,
        "embedding_dim": cfg.embedding_dim,
        "dropout": cfg.predictor_dropout,
    }
    predictor = build_predictor(cfg).to(cfg.device)
    sigreg = SIGReg().to(cfg.device)
    metrics = checkpoint_dir / "metrics.jsonl"

    # ----------------------------------
    # Optimizer and scheduler
    # ----------------------------------
    g1 = {"params": neur_enc.parameters(), "lr": cfg.neur_enc_lr, "weight_decay": cfg.neur_enc_weight_decay}
    g2 = {"params": predictor.parameters(), "lr": cfg.predictor_lr, "weight_decay": cfg.predictor_weight_decay}
    opt = torch.optim.AdamW([g1, g2])

    warmup_steps = len(train)
    total_steps = len(train) * cfg.epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-5)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])
    scaler = GradScaler(enabled=torch.device(cfg.device).type == "cuda")

    # ----------------------------------
    # Training loop
    # ----------------------------------
    start_epoch = 0
    if checkpoint is not None:
        neur_enc.load_state_dict(checkpoint["neural_encoder"])
        predictor.load_state_dict(checkpoint["predictor"])
        opt.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint.get("best_val", checkpoint["val_lejepa"])
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        print(f"Resuming {resume_path} at epoch {start_epoch + 1}/{cfg.epochs}")

    # ----------------------------------
    # Optional experiment tracking
    # ----------------------------------
    run = None
    if cfg.get("wandb", {}).get("enabled", False):
        import wandb

        run = stack.enter_context(wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            mode=cfg.wandb.mode,
            name=cfg.run_name,
            dir=str(checkpoint_dir.resolve()),
            config=OmegaConf.to_container(cfg, resolve=True),
        ))

    for epoch in range(start_epoch, cfg.epochs):
        neur_enc.train()
        predictor.train()
        train_loss = 0.0
        train_inv = train_sigreg = 0.0
        for batch in tqdm.tqdm(train, desc=f"Epoch {epoch + 1}/{cfg.epochs}"):
            xs = batch["stimulus_features"].to(cfg.device)
            y = batch["neural_response"].to(cfg.device)
            population_id = batch["population_id"].to(cfg.device)

            opt.zero_grad()

            with autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(cfg.device).type == "cuda"):
                stim_proj = predictor(xs)
                neur_proj = neur_enc(y, population_id)
                proj = torch.stack((stim_proj, neur_proj), dim=0)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = cfg.lamb * sigreg_loss + (1 - cfg.lamb) * inv_loss

            scaler.scale(lejepa_loss).backward()
            scaler.step(opt)
            scaler.update()
            encoder_lr, predictor_lr = scheduler.get_last_lr()
            scheduler.step()

            train_loss += lejepa_loss.item() * len(y)
            train_inv += inv_loss.detach() * len(y)
            train_sigreg += sigreg_loss.detach() * len(y)

        count = len(train) * cfg.bs if train.drop_last else len(train_ds)
        scores = {
            "epoch": epoch, "train_lejepa": train_loss / count,
            "train_inv": train_inv.item() / count, "train_sigreg": train_sigreg.item() / count,
            "neur_enc_lr": encoder_lr, "predictor_lr": predictor_lr,
        }

        # ----------------------------------
        # Evaluation
        # ----------------------------------
        neur_enc.eval(), predictor.eval()
        val_lejepa = 0.0
        val_sigreg = 0.0
        val_inv = 0.0
        num_samples = 0
        with torch.inference_mode():
            for batch in val:
                xs = batch["stimulus_features"].to(cfg.device)
                y = batch["neural_response"].to(cfg.device)
                with autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(cfg.device).type == "cuda"):
                    stim_proj = predictor(xs)
                    neur_proj = neur_enc(y, batch["population_id"].to(cfg.device))
                    proj = torch.stack((stim_proj, neur_proj), dim=0)
                    inv_loss = (proj.mean(0) - proj).square().mean()
                    sigreg_loss = sigreg(proj)
                    lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)

                batch_size = xs.size(0)
                val_lejepa += lejepa_loss.item() * batch_size
                val_sigreg += sigreg_loss.item() * batch_size
                val_inv += inv_loss.item() * batch_size
                num_samples += batch_size

        if not final_epoch:
            val_lejepa /= num_samples
            val_sigreg /= num_samples
            val_inv /= num_samples
            scores.update(val_lejepa=val_lejepa, val_sigreg=val_sigreg, val_inv=val_inv)
        else:
            val_lejepa = None

        with metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(scores) + "\n")
        if run is not None:
            run.log(scores, step=epoch)

        save_epoch = epoch == cfg.epochs - 1 if final_epoch else val_lejepa < best_val
        if save_epoch:
            best_val = val_lejepa
        if save_epoch or resume:
            state = {
                "epoch": epoch, "val_lejepa": val_lejepa, "best_val": best_val,
                "neural_encoder": neur_enc.state_dict(),
                "predictor": predictor.state_dict(),
                "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "config": OmegaConf.to_container(cfg),
                "rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            paths = ([checkpoint_path] if save_epoch else []) + ([last_path] if resume else [])
            for path in paths:
                temporary = path.with_suffix(".tmp")
                torch.save(state, temporary)
                temporary.replace(path)
            if checkpoint_callback is not None:
                checkpoint_callback()


@hydra.main(version_base=None, config_path="../", config_name="config")
def main(cfg: DictConfig):
    train(cfg)

if __name__ == "__main__":
    main()
