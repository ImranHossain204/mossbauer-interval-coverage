"""
nets.py -- neural estimators for the ML paper.

One architecture (the position-aware CNN of cnn_v2.py, with a velocity
coordinate channel and a flattening head), trained with a Gaussian
negative log-likelihood head (mean and log-variance per target), using
the beta-NLL loss (beta = 0.5) and gradient clipping; plain Gaussian NLL
was unstable (one of the first two members diverged after the switch from
the MSE warm-up, validation NLL +0.21 vs -0.76).
Five members per generator give three neural uncertainty estimates:

  single  : member 0, its own predicted sigma (aleatoric only)
  spread  : mean and SD of the five member means (what Phase 8 called
            "ensemble"; epistemic only)
  deep    : Lakshminarayanan et al. deep ensemble, mixture of the five
            Gaussians: var = mean(sigma^2) + var(means)

Targets: the family's spectral parameters (+ t for thick), not the
nuisance amplitude a. Inputs: percent absorption, sign-flipped, median
subtracted, divided by its maximum (scale-free; the noise level relative
to the depth stays visible).
"""
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)
N_CH = 512


def prep(Y):
    a = -np.asarray(Y, dtype=np.float64)
    a = a - np.median(a, axis=1, keepdims=True)
    a = a / (a.max(axis=1, keepdims=True) + 1e-12)
    return a.astype(np.float32)


def targets(Ymat, fam, thick):
    k = {"D": 5, "T": 9}[fam]
    cols = list(range(k)) + ([k + 1] if thick else [])
    return Ymat[:, cols]


class Net(nn.Module):
    def __init__(self, n_out):
        super().__init__()

        def cbr(cin, cout, k, s=1):
            return nn.Sequential(nn.Conv1d(cin, cout, k, stride=s, padding=k // 2),
                                 nn.BatchNorm1d(cout), nn.ReLU(inplace=True))
        self.body = nn.Sequential(
            cbr(2, 16, 9), cbr(16, 32, 7, 2), cbr(32, 32, 7), cbr(32, 64, 7, 2),
            cbr(64, 64, 5), cbr(64, 96, 5, 2), cbr(96, 96, 5), cbr(96, 96, 3, 2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(96 * 32, 256),
                                  nn.ReLU(inplace=True), nn.Dropout(0.1),
                                  nn.Linear(256, 2 * n_out))
        self.n_out = n_out
        self.register_buffer("coord", torch.linspace(-1, 1, N_CH).view(1, 1, N_CH))

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.cat([x, self.coord.expand(x.shape[0], -1, -1)], dim=1)
        o = self.head(self.body(x))
        mu, logv = o[:, :self.n_out], o[:, self.n_out:]
        return mu, logv.clamp(-12, 6)


def gnll(mu, logv, z):
    return 0.5 * (logv + (z - mu) ** 2 / logv.exp()).mean()


def beta_nll(mu, logv, z, beta=0.5):
    """beta-NLL (Seitzer et al., ICLR 2022): each point's NLL weighted by
    its (detached) variance^beta, which stops the variance head from
    stalling the mean fit. Plain Gaussian NLL is beta = 0."""
    w = logv.exp().detach() ** beta
    return (0.5 * (logv + (z - mu) ** 2 / logv.exp()) * w).mean()


def _batched(net, x, bs=500):
    mus, lvs = [], []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            m, l = net(x[i:i + bs]); mus.append(m); lvs.append(l)
    return torch.cat(mus), torch.cat(lvs)


def train(Xtr, Ztr, Xva, Zva, epochs=14, bs=128, lr=2e-3, seed=0,
          warm=3, log=print, ckpt=None):
    """
    X: prepped inputs. Z: targets in physical units. The first `warm`
    epochs train the mean with MSE (stabilises Gaussian-NLL training),
    then Gaussian NLL for mean and variance. With `ckpt`, the full
    training state is saved after every epoch and training resumes from
    it if the file exists (background jobs have a time limit).
    """
    torch.manual_seed(seed); np.random.seed(seed)
    mu0, sd0 = Ztr.mean(0), Ztr.std(0) + 1e-12
    xtr, xva = torch.tensor(Xtr), torch.tensor(Xva)
    ztr = torch.tensor((Ztr - mu0) / sd0, dtype=torch.float32)
    zva = torch.tensor((Zva - mu0) / sd0, dtype=torch.float32)
    net = Net(Ztr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    best, state, ep0 = np.inf, None, 0
    if ckpt is not None:
        import os
        if os.path.exists(ckpt):
            c = torch.load(ckpt, weights_only=False)
            net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"])
            sched.load_state_dict(c["sched"]); torch.set_rng_state(c["rng"])
            best, state, ep0 = c["best"], c["state"], c["ep"] + 1
            log("    resumed at epoch %d" % ep0)
    for ep in range(ep0, epochs):
        t0 = time.time(); net.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            m, l = net(xtr[idx])
            loss = ((m - ztr[idx]) ** 2).mean() if ep < warm else beta_nll(m, l, ztr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        net.eval()
        m, l = _batched(net, xva)
        v = gnll(m, l, zva).item() if ep >= warm else ((m - zva) ** 2).mean().item()
        if ep >= warm and v < best:
            best = v; state = {k: t.clone() for k, t in net.state_dict().items()}
        log("    epoch %2d  val %s %.4f  (%.0f s)"
            % (ep, "nll" if ep >= warm else "mse", v, time.time() - t0))
        if ckpt is not None:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), rng=torch.get_rng_state(),
                            best=best, state=state, ep=ep), ckpt)
    net.load_state_dict(state)
    return net, mu0, sd0


def predict(net, X, mu0, sd0):
    net.eval()
    m, l = _batched(net, torch.tensor(X))
    return m.numpy() * sd0 + mu0, np.exp(0.5 * l.numpy()) * sd0


def save(path, net, mu0, sd0):
    torch.save(dict(state=net.state_dict(), mu0=mu0, sd0=sd0, n_out=net.n_out), path)


def load(path):
    d = torch.load(path, weights_only=False)
    net = Net(d["n_out"]); net.load_state_dict(d["state"]); net.eval()
    return net, d["mu0"], d["sd0"]


def ensemble(members, X):
    """members: list of (net, mu0, sd0). Returns dict of three estimates."""
    M, S = zip(*[predict(n, X, m, s) for n, m, s in members])
    M, S = np.stack(M), np.stack(S)
    mean = M.mean(0)
    return dict(single=(M[0], S[0]),
                spread=(mean, M.std(0, ddof=1)),
                deep=(mean, np.sqrt((S ** 2).mean(0) + M.var(0))))
