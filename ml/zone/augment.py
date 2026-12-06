"""Augmentation for REAL captures (use only on the training split, never before splitting).

Each transform is something that really varies between taps on the court:
  shift      the trigger fires a sample or two earlier/later
  gain       harder / softer contact (then re-clip at the ADC rails)
  noise      ADC noise and Wi-Fi/USB interference
  offset     the rest level drifts a little after calibration
  wander     slow strain from moving the racket
  stretch    +/-2% frequency change (string tension, temperature, grip)
Polarity flips are NOT used: the sign of the first swing carries left/right and
top/bottom information.
"""
import numpy as np

from common import ADC_HALF, N


def augment_one(x, rng):
    x = np.asarray(x, dtype=float)
    # time stretch around the trigger
    s = rng.uniform(0.98, 1.02)
    t = np.arange(N) * s
    y = np.interp(t, np.arange(N), x, right=x[-16:].mean())
    # shift by up to 2 samples, pad with the end level
    k = int(rng.integers(-2, 3))
    if k > 0:
        y = np.concatenate([y[k:], np.full(k, y[-8:].mean())])
    elif k < 0:
        y = np.concatenate([np.full(-k, y[0]), y[:k]])
    y = y * np.exp(rng.uniform(np.log(0.7), np.log(1.6)))
    y = y + rng.normal(0, rng.uniform(0, 15), N)
    y = y + rng.normal(0, 10)
    y = y + rng.uniform(0, 15) * np.sin(2 * np.pi * rng.uniform(3, 30) * np.arange(N) / 2000 + rng.uniform(0, 6.3))
    return np.clip(np.round(y), -ADC_HALF, ADC_HALF - 1).astype(np.int16)


def augment(piezo, labels, copies, rng):
    """Return `copies` augmented versions of every capture (originals included once)."""
    piezo = np.asarray(piezo)
    out_x = [piezo.astype(np.int16)]
    out_y = [np.asarray(labels)]
    for _ in range(copies):
        out_x.append(np.stack([augment_one(x, rng) for x in piezo]))
        out_y.append(np.asarray(labels))
    return np.concatenate(out_x), np.concatenate(out_y)


def augment_batch(piezo, rng):
    """Vectorised augment_one for big (n, 256) arrays: used for fresh 'online' augmentation
    of the training set at every epoch (train_sklearn.py --online_aug)."""
    x = np.asarray(piezo, dtype=np.float32)
    n = len(x)
    s = rng.uniform(0.98, 1.02, (n, 1))
    k = rng.integers(-2, 3, (n, 1))
    t = np.clip(np.arange(N)[None, :] * s + k, 0, N - 1)
    i0 = np.floor(t).astype(np.int64)
    i1 = np.minimum(i0 + 1, N - 1)
    w = (t - i0).astype(np.float32)
    y = np.take_along_axis(x, i0, 1) * (1 - w) + np.take_along_axis(x, i1, 1) * w
    y *= np.exp(rng.uniform(np.log(0.7), np.log(1.6), (n, 1))).astype(np.float32)
    y += rng.normal(0, 1, (n, N)).astype(np.float32) * rng.uniform(0, 15, (n, 1)).astype(np.float32)
    y += rng.normal(0, 10, (n, 1)).astype(np.float32)
    tt = np.arange(N)[None, :] / 2000
    y += (rng.uniform(0, 15, (n, 1)) * np.sin(2 * np.pi * rng.uniform(3, 30, (n, 1)) * tt
                                              + rng.uniform(0, 6.3, (n, 1)))).astype(np.float32)
    return np.clip(np.round(y), -ADC_HALF, ADC_HALF - 1).astype(np.int16)
