#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import numpy as np


# ----------------------------------
# Channel-wise response metrics
# ----------------------------------
def channel_metrics(predictions, targets):
    predictions, targets = predictions.astype(np.float64), targets.astype(np.float64)
    mse = np.mean((predictions - targets) ** 2, axis=0)
    x = predictions - predictions.mean(axis=0)
    y = targets - targets.mean(axis=0)
    denominator = np.sqrt((x ** 2).sum(axis=0) * (y ** 2).sum(axis=0))
    # Pearson correlation is undefined for constant predictions or targets.
    correlation = np.full_like(denominator, np.nan)
    np.divide((x * y).sum(axis=0), denominator, out=correlation, where=denominator > 0)
    return correlation, mse


# ----------------------------------
# MBS correlation ceiling, reference 78d601fd
# ----------------------------------
def correlation_ceiling(repetitions):
    """Match data_prep/helpers.py and load_neural_data; input: repeats x images x sites."""
    responses = np.asarray(repetitions, dtype=np.float64).transpose(2, 1, 0)
    norm = ((responses - np.nanmean(responses, axis=-2, keepdims=True))
            / np.nanstd(responses, axis=-2, keepdims=True, ddof=0))
    noise = np.nanmean(np.nanvar(norm, axis=-1, ddof=1), axis=-1)
    signal = np.clip(1.0 - noise, 0.0, None)
    snr = signal / np.maximum(noise, 1e-12)
    ceiling_percent = 100.0 * snr / (snr + 1.0 / responses.shape[-1])
    return np.sqrt(ceiling_percent / 100.0 + 1e-6)


# ----------------------------------
# Fraction of explainable variance explained
# ----------------------------------
def noise_statistics(repetitions):
    repetitions = np.asarray(repetitions, dtype=np.float64)
    if repetitions.ndim != 3 or repetitions.shape[0] < 2:
        raise ValueError("Expected at least two repetitions: (repeats, images, channels)")
    noise = repetitions.var(axis=0, ddof=1).mean(axis=0)
    mean_variance = repetitions.mean(axis=0).var(axis=0)
    mean_noise = noise / len(repetitions)
    signal = mean_variance - mean_noise
    total = repetitions.var(axis=(0, 1))
    fraction = np.full_like(signal, np.nan)
    np.divide(signal, total, out=fraction, where=total > 0)
    return {"mean_response_variance": mean_variance, "single_trial_noise": noise,
            "mean_response_noise": mean_noise, "explainable_variance": signal,
            "explainable_fraction": fraction}


def score_mse(mse, statistics):
    signal = statistics["explainable_variance"]
    feve = np.full_like(signal, np.nan)
    np.divide(np.asarray(mse) - statistics["mean_response_noise"], signal,
              out=feve, where=signal > 0)
    return 1 - feve