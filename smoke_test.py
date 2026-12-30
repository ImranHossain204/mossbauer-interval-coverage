"""
smoke_test.py -- quick check (about a minute) that this checkout reproduces the paper.

1. The archived folded spectra are reproduced from the raw count files by the fold.
2. The raw counts are Poisson in the lowest-gradient quarter of channels
   (paper: dispersion index 0.83-1.21, Fig. 1c).
3. The first test spectra of the D-thin generator are regenerated from their seeds
   (Table 3) and match the truths stored in results/, and refitting them gives the
   stored estimates.
"""
import numpy as np

import fold as FD
import make_datasets as MD
import eval_classical as EC
from paths import spec
from read_real import read_spectrum

ok = True

# 1. fold reproduction (LaFeO3 600 and 800 have both raw and archived folded files)
for name, raw_file in (("LaFeO3_600", "LF0 600.txt"), ("LaFeO3_800", "LEO 800.txt")):
    raw = np.loadtxt(spec(name, raw_file))
    F = FD.fold(raw, 512.11)
    f = spec(name, "ex.txt")
    B = float(open(f, encoding="latin-1").read().split()[12])
    _, y_arch, _ = read_spectrum(f)
    y_new = 100 * (F / B - 1)
    sd = 100 * np.sqrt(2 * F.mean()) / B          # Poisson sd of y, percentage points
    rel = np.sqrt(np.mean((y_new - y_arch) ** 2)) / sd
    print(f"fold {name}: rms(refold - archived) = {rel:.3f} Poisson sd")
    ok &= rel < 0.05

# 2. Poisson check
from make_figures import dispersion_low_gradient
disp = dispersion_low_gradient()
print("dispersion (lowest-gradient quarter):", {k: round(float(v), 3) for k, v in disp.items()})
ok &= all(0.8 < v < 1.25 for v in disp.values())

# 3. regenerate D-thin test spectra 0..2 and refit spectrum 0
stored = np.load("results/D_thin__thin__fold.npz", allow_pickle=True)
base = 10 ** 7 * 1 + 2 * 10 ** 6                      # generator g = 0, test split
for i in range(3):
    y, _, tgt, B, _ = MD.one(("D", False, base + i, False))
    same = np.allclose(tgt, stored["truth"][i], rtol=0, atol=1e-6)
    print(f"test spectrum {i}: truth reproduced = {same}")
    ok &= same
y, _, tgt, B, _ = MD.one(("D", False, base, False))
rng = np.random.default_rng(12345)
o, _ = EC.analyse(y.astype(float), B, tgt, "D", False, False, rng)
est = EC.canon("D", o["fold_prof"][0], o["fold_prof"][1])[0]
diff = np.max(np.abs(np.asarray(est) - stored["est"][0][3]))
print(f"refit spectrum 0 (fold covariance): max |estimate - stored| = {diff:.2e}")
ok &= diff < 1e-3

print("SMOKE TEST", "PASSED" if ok else "FAILED")
