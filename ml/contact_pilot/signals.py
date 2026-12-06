"""CPU training and portable JSON weights for 256-sample, 2 kHz piezo captures."""
import numpy as np

N = 256
HZ = 2000
FREQ = np.fft.rfftfreq(N, 1 / HZ)
BANDS = ((15, 50), (50, 150), (150, 300), (300, 600), (600, 1001))
FEATURES = [f"power_{a}_{b}" for a, b in BANDS] + [
    "energy_0_8ms", "energy_8_32ms", "energy_32_64ms",
    "centroid_Hz", "last_above_20pct_ms", "log_peak", "log_rms"]
GRID = [f"{r}_{c}" for r in ("upper","middle","lower") for c in ("left","center","right")]
PILOT = ["middle_left", "middle_center", "middle_right", "frame"]
FULL = GRID + ["frame"]


def wave(x):
    a = np.asarray(x, dtype=float)
    if a.shape != (N,) or not np.isfinite(a).all():
        raise ValueError("Expected 256 finite 2 kHz piezo samples")
    return a


def features(x):
    a = wave(x)
    a = a - a.mean()
    sq = a ** 2
    power = abs(np.fft.rfft(a)) ** 2
    total = max(power.sum(), 1e-12)
    time_total = max(sq.sum(), 1e-12)
    peak = np.max(abs(a))
    tail = np.flatnonzero(abs(a) > 0.2 * peak)
    return [power[(FREQ >= lo) & (FREQ < hi)].sum() / total for lo, hi in BANDS] + [
        sq[:16].sum()/time_total, sq[16:64].sum()/time_total, sq[64:128].sum()/time_total,
        np.dot(FREQ, power)/total, float(tail[-1])/2 if len(tail) else 0.,
        np.log1p(peak), np.log1p(np.sqrt(sq.mean()))]


def variants(x, copies, rng):
    a = wave(x)
    yield a
    for _ in range(copies):
        gain = rng.uniform(.90, 1.10)
        noise = rng.normal(0, rng.uniform(.005, .02) * a.std(), N)
        yield np.rint(a * gain + noise)


def softmax(z):
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def fit(rows, copies=6, epochs=120, seed=28):
    """Full-batch gradient descent on class-balanced, L2-regularized cross-entropy."""
    rng = np.random.default_rng(seed)
    classes = sorted({r['label'] for r in rows})
    if len(classes) < 2:
        raise ValueError("Need at least two observed classes")
    originals = np.array([features(r['x']) for r in rows])
    mean, sd = originals.mean(axis=0), originals.std(axis=0)
    sd[sd < 1e-8] = 1.0
    samples, labels = [], []
    for r in rows:
        for x in variants(r['x'], copies, rng):
            samples.append(features(x))
            labels.append(classes.index(r['label']))
    X = (np.array(samples)-mean)/sd
    y = np.eye(len(classes))[labels]
    weight = 1.0 / np.bincount(labels)[labels]
    weight /= weight.sum()
    W = np.zeros((X.shape[1], len(classes)))
    b = np.zeros(len(classes))
    history = []
    for epoch in range(epochs+1):
        p = softmax(X @ W + b)
        loss = -np.dot(weight, np.log(p[np.arange(len(y)), labels].clip(1e-15))) + .01*(W**2).sum()
        history.append(float(loss))
        if epoch < epochs:
            grad = (p-y)*weight[:, None]
            W -= .08*(X.T@grad + .02*W)
            b -= .08*grad.sum(axis=0)
    return dict(version=1, features=FEATURES, classes=classes, mean=mean.tolist(),
                sd=sd.tolist(), W=W.tolist(), b=b.tolist(), original_count=len(rows),
                training_windows=len(y), copies=copies, epochs=epochs), history


def predict(model, x):
    if model['features'] != FEATURES or model['version'] != 1:
        raise ValueError("Feature version mismatch")
    row = (np.array(features(x))-model['mean'])/model['sd']
    p = softmax((row @ model['W'] + model['b'])[None, :])[0]
    return model['classes'][int(p.argmax())], float(p.max())
