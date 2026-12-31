#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data.cached_tvsd import CachedTVSDDataset
from data.dino_layers import ALPHAS
from models.decoder import DecoderHead, LinearDecoder, TransformerResponseDecoder
from models.neural_enc import NeuralEncoder
from models.predictor import build_predictor


# ----------------------------------
# Frozen VC-JEPA representations
# ----------------------------------
def load_models(state, device):
    cfg = state["config"]
    encoder = NeuralEncoder.from_state_dict(state["neural_encoder"])
    predictor = build_predictor(cfg)
    predictor.load_state_dict(state["predictor"])
    return [model.to(device).eval().requires_grad_(False) for model in (encoder, predictor)]


def readout(cfg, channels):
    if cfg.decoder_representation == "tokens":
        return TransformerResponseDecoder(**cfg.transformer_decoder_config)
    if cfg.decoder_representation == "dino":
        if cfg.decoder_type == "linear":
            return LinearDecoder(channels, cfg.feature_dim)
        return DecoderHead(channels, cfg.feature_dim, cfg.decoder_hidden_dim)
    return DecoderHead(channels, cfg.embedding_dim, cfg.decoder_hidden_dim)


def global_features(features):
    return features[:, 0] if features.ndim == 3 else features


# ----------------------------------
# Fit a readout on one population
# ----------------------------------
def train_decoder(config, output, method, checkpoint=None, epochs=50, device="cuda"):
    direct = method in ("ridge", "mlp")
    source = {} if direct else torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(config if direct else source["config"])
    cfg.decoder_epochs = epochs
    cfg.decoder_representation = "dino" if direct else method
    cfg.decoder_type = {"ridge": "linear", "tokens": "transformer"}.get(method, "mlp")
    cfg.decoder_hidden_dim = 128
    if not direct:
        cfg.checkpoint_path = str(checkpoint)
        encoder, predictor = load_models(source, device)

    train = CachedTVSDDataset(cfg, "train")
    val = CachedTVSDDataset(cfg, "val")
    channels = train.responses.shape[1]
    cfg.feature_dim = train.features.shape[-1]
    if direct and train.features.ndim == 3:
        train.features = global_features(train.features)
        val.features = global_features(val.features)
    if method == "tokens":
        cfg.bs = 64
        if cfg.predictor_type != "vit":
            raise ValueError("Token decoding requires a ViT checkpoint")
        cfg.transformer_decoder_config = dict(num_channels=channels, input_dim=cfg.vit_config.hidden_dim,
                                              hidden_dim=128, num_layers=1, num_heads=4, dropout=0.1)

    @torch.no_grad()
    def features(batch):
        if method == "target":
            return encoder(batch["neural_response"].to(device), batch["population_id"].to(device))
        x = batch["stimulus_features"].to(device)
        if direct:
            return global_features(x)
        return predictor.forward_tokens(x) if method == "tokens" else predictor(x)

    torch.manual_seed(cfg.seed)
    decoder = readout(cfg, channels).to(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    state = {key: source[key] for key in ("neural_encoder", "predictor") if key in source}
    state.update(config=OmegaConf.to_container(cfg, resolve=True), num_channels=channels,
                 decoder_type=cfg.decoder_type)
    best = float("inf")

    # ----------------------------------
    # Select by validation MSE
    # ----------------------------------
    bs = cfg.bs
    batches = DataLoader(train, batch_size=bs, shuffle=True)
    validation = DataLoader(val, batch_size=bs)
    if method == "ridge":
        x = global_features(train.features).float().to(device)
        y = train.responses.to(device)
    else:
        optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-3, weight_decay=1e-2)

    for epoch in range(len(ALPHAS) if method == "ridge" else epochs):
        if method == "ridge":
            decoder.fit(x, y, ALPHAS[epoch])
            state["alpha"] = ALPHAS[epoch]
        else:
            decoder.train()
            for batch in batches:
                loss = F.mse_loss(decoder(features(batch)), batch["neural_response"].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        decoder.eval()
        error = 0.
        with torch.inference_mode():
            for batch in validation:
                target = batch["neural_response"].to(device)
                error += F.mse_loss(decoder(features(batch)), target).item() * len(target)
        error /= len(val)
        if error < best:
            best = error
            torch.save(dict(state, decoder=decoder.state_dict(), epoch=epoch, val_mse=error),
                       output / "best.pt")
    return output / "best.pt"