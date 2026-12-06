"""A small 1-D residual CNN written in pure NumPy: forward pass, backpropagation, Adam.

No PyTorch and no GPU needed: it trains on any laptop CPU. Every gradient is checked against
finite differences in tests/test_cnn_numpy.py.

Network (input = 2 channels x 256 samples: piezo/2048 and piezo/peak)
    conv 2->16  k9 s2  ReLU      128 samples
    conv 16->32 k7 s2  ReLU       64
    conv 32->48 k5 s2  ReLU       32
    residual block 48 (conv k5, ReLU, conv k5, + skip, ReLU)
    conv 48->64 k5 s2  ReLU       16
    global average + max pool  -> 128
    concat the standardised tab features (17 piezo [+13 IMU])
    dense -> 128 ReLU
    heads: zone logits (11)  and  hit point (u, v)
"""
import numpy as np

DT = np.float32


class Conv1D:
    def __init__(self, cin, cout, k, stride, rng):
        self.cin, self.cout, self.k, self.s, self.p = cin, cout, k, stride, k // 2
        self.W = rng.normal(0, np.sqrt(2.0 / (cin * k)), (cout, cin * k)).astype(DT)
        self.b = np.zeros(cout, DT)

    def forward(self, x):
        B, C, L = x.shape
        k, s, p = self.k, self.s, self.p
        Lout = (L + 2 * p - k) // s + 1
        xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
        idx = np.arange(k)[None, :] + s * np.arange(Lout)[:, None]
        cols = xp[:, :, idx].transpose(0, 2, 1, 3).reshape(B * Lout, C * k)
        self.cache = (cols, B, C, L, Lout)
        out = cols @ self.W.T + self.b
        return out.reshape(B, Lout, self.cout).transpose(0, 2, 1)

    def backward(self, dout):
        cols, B, C, L, Lout = self.cache
        d2 = dout.transpose(0, 2, 1).reshape(B * Lout, self.cout)
        self.dW = d2.T @ cols
        self.db = d2.sum(0)
        dcols = (d2 @ self.W).reshape(B, Lout, C, self.k).transpose(0, 2, 1, 3)
        dxp = np.zeros((B, C, L + 2 * self.p), dtype=dout.dtype)
        for j in range(self.k):
            dxp[:, :, j: j + self.s * (Lout - 1) + 1: self.s] += dcols[:, :, :, j]
        return dxp[:, :, self.p: self.p + L]

    def params(self):
        return [("W", self.W, self.dW, True), ("b", self.b, self.db, False)]


class Dense:
    def __init__(self, nin, nout, rng, scale=None):
        sd = np.sqrt(2.0 / nin) if scale is None else scale
        self.W = rng.normal(0, sd, (nin, nout)).astype(DT)
        self.b = np.zeros(nout, DT)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(0)
        return dout @ self.W.T

    def params(self):
        return [("W", self.W, self.dW, True), ("b", self.b, self.db, False)]


class ReLU:
    def forward(self, x):
        self.m = x > 0
        return x * self.m

    def backward(self, d):
        return d * self.m


class ResBlock:
    def __init__(self, c, k, rng):
        self.a = Conv1D(c, c, k, 1, rng)
        self.b = Conv1D(c, c, k, 1, rng)
        self.b.W *= 0.5                      # start close to identity
        self.r1, self.r2 = ReLU(), ReLU()

    def forward(self, x):
        h = self.r1.forward(self.a.forward(x))
        return self.r2.forward(self.b.forward(h) + x)

    def backward(self, d):
        d = self.r2.backward(d)
        dh = self.a.backward(self.r1.backward(self.b.backward(d)))
        return dh + d

    def layers(self):
        return [self.a, self.b]


class ZoneCNN:
    def __init__(self, n_tab, n_classes=11, seed=0):
        rng = np.random.default_rng(seed)
        self.n_tab, self.n_classes = n_tab, n_classes
        self.c1 = Conv1D(2, 16, 9, 2, rng)
        self.c2 = Conv1D(16, 32, 7, 2, rng)
        self.c3 = Conv1D(32, 48, 5, 2, rng)
        self.res = ResBlock(48, 5, rng)
        self.c4 = Conv1D(48, 64, 5, 2, rng)
        self.relus = [ReLU() for _ in range(5)]
        self.fc = Dense(128 + n_tab, 128, rng)
        self.cls = Dense(128, n_classes, rng, scale=0.01)
        self.loc = Dense(128, 2, rng, scale=0.01)

    def layers(self):
        return [self.c1, self.c2, self.c3] + self.res.layers() + [self.c4, self.fc, self.cls, self.loc]

    def forward(self, wave, tab):
        r = self.relus
        h = r[0].forward(self.c1.forward(wave))
        h = r[1].forward(self.c2.forward(h))
        h = r[2].forward(self.c3.forward(h))
        h = self.res.forward(h)
        h = r[3].forward(self.c4.forward(h))
        self.hshape = h.shape
        self.argmax = h.argmax(2)
        pooled = np.concatenate([h.mean(2), h.max(2)], 1)
        z = np.concatenate([pooled, tab], 1)
        z = r[4].forward(self.fc.forward(z))
        return self.cls.forward(z), self.loc.forward(z)

    def backward(self, dlogits, dloc):
        dz = self.cls.backward(dlogits) + self.loc.backward(dloc)
        dz = self.fc.backward(self.relus[4].backward(dz))
        dpool = dz[:, :128]
        B, C, L = self.hshape
        dh = np.repeat((dpool[:, :C] / L)[:, :, None], L, axis=2)
        bi, ci = np.meshgrid(np.arange(B), np.arange(C), indexing="ij")
        dh[bi, ci, self.argmax] += dpool[:, C:]
        r = self.relus
        dh = self.c4.backward(r[3].backward(dh))
        dh = self.res.backward(dh)
        dh = self.c3.backward(r[2].backward(dh))
        dh = self.c2.backward(r[1].backward(dh))
        self.c1.backward(r[0].backward(dh))

    def n_params(self):
        return sum(L.W.size + L.b.size for L in self.layers())

    def state(self):
        return {"%d_%s" % (i, n): w for i, L in enumerate(self.layers()) for n, w in (("W", L.W), ("b", L.b))}

    def load(self, st):
        for i, L in enumerate(self.layers()):
            L.W[...] = st["%d_W" % i]
            L.b[...] = st["%d_b" % i]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def zone_loss(logits, y, smooth=0.05):
    """Cross-entropy with label smoothing. Returns (loss, dlogits)."""
    B, K = logits.shape
    p = softmax(logits.astype(np.float64))
    q = np.full((B, K), smooth / K)
    q[np.arange(B), y] += 1 - smooth
    loss = -np.sum(q * np.log(p + 1e-12)) / B
    return loss, ((p - q) / B).astype(logits.dtype)


def loc_loss(loc, uv, mask):
    """Smooth-L1 on (u, v), only where mask is 1 (impacts on the face)."""
    d = loc - uv
    a = np.abs(d)
    hub = np.where(a < 1, 0.5 * d * d, a - 0.5).sum(1)
    den = max(float(mask.sum()), 1.0)
    loss = float((hub * mask).sum() / den)
    g = np.clip(d, -1, 1) * mask[:, None] / den
    return loss, g.astype(loc.dtype)


def partial_loss(logits, sweet, zone, center):
    """Real taps: known zone -> cross-entropy; else sweet -> must be centre,
    mishit -> anything but centre (-log(1 - p_centre))."""
    B, K = logits.shape
    p = softmax(logits.astype(np.float64))
    pc = np.clip(p[:, center], 1e-9, 1 - 1e-9)
    loss = np.zeros(B)
    g = np.zeros((B, K))
    known = zone >= 0
    sw = (~known) & (sweet == 1)
    mi = (~known) & (sweet == 0)
    if known.any():
        loss[known] = -np.log(p[known, zone[known]] + 1e-12)
        g[known] = p[known]
        g[known, zone[known]] -= 1
    if sw.any():
        loss[sw] = -np.log(pc[sw])
        g[sw] = p[sw]
        g[sw, center] -= 1
    if mi.any():
        loss[mi] = -np.log(1 - pc[mi])
        f = (pc[mi] / (1 - pc[mi]))[:, None]
        gi = -f * p[mi]
        gi[:, center] += f[:, 0]
        g[mi] = gi
    return float(loss.mean()), (g / B).astype(logits.dtype)


class Adam:
    def __init__(self, model, lr=2e-3, wd=1e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.model, self.lr, self.wd, self.b1, self.b2, self.eps = model, lr, wd, b1, b2, eps
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for i, L in enumerate(self.model.layers()):
            for name, w, g, decay in L.params():
                key = (i, name)
                if key not in self.m:
                    self.m[key] = np.zeros_like(w)
                    self.v[key] = np.zeros_like(w)
                m, v = self.m[key], self.v[key]
                m *= self.b1
                m += (1 - self.b1) * g
                v *= self.b2
                v += (1 - self.b2) * g * g
                if decay:
                    w -= self.lr * self.wd * w
                w -= (self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)).astype(w.dtype)
