"""
smoke_test.py -- quick check (a few seconds) that this checkout reproduces the paper.

1. The archived folded spectra are reproduced from the raw count files by the fold.
2. The raw counts are Poisson in the lowest-gradient quarter of channels
   (paper: dispersion index 0.83-1.21 for the nine raw files, figure 1(c)).
3. The first test spectra of the thin distribution model are regenerated from their
   seeds and match the truths stored in results/, and refitting the first one from
   six random starts gives the stored estimates.
4. tables/ holds what make_tables.py computes from results/ (tables 4, 5, S4, S6-S12 and S15-S17 checked).
"""
import csv
import numpy as np

import fold as FD
import make_datasets as MD
import make_tables
import prior_starts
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
from noise_check import raw_dispersions
disp = raw_dispersions()
print("dispersion (lowest-gradient quarter):", {k: round(float(v), 3) for k, v in disp.items()})
ok &= all(0.8 < v < 1.25 for v in disp.values())

# 3. regenerate the first test spectra and refit spectrum 0
stored = np.load("results/prior_starts__D_thin__thin.npz")
fam, gen_thick, ana_thick, base, _, _ = prior_starts.SETS["D_thin__thin"]
for i in range(3):
    _, _, truth, _, _ = MD.one((fam, gen_thick, base + i, False))
    same = np.allclose(truth, stored["truth"][i], rtol=0, atol=1e-6)
    print(f"test spectrum {i}: truth reproduced = {same}")
    ok &= same
est = prior_starts.one((fam, gen_thick, ana_thick, base, False, False))[0]
diff = np.max(np.abs(est[3] - stored["est"][0][3]))
print(f"refit spectrum 0 (fold covariance): max |estimate - stored| = {diff:.2e}")
ok &= diff < 1e-3

# 4. stored tables
make_tables.write = lambda name, header, rows: make_tables.T_OUT.__setitem__(name, [header] + rows)
make_tables.coverage_table(); make_tables.calibration(); make_tables.measured(); make_tables.controls()
for name, rows in make_tables.T_OUT.items():
    with open(f"tables/table_{name}.csv", newline="", encoding="utf-8") as f:
        same = list(csv.reader(f)) == [[str(x) for x in r] for r in rows]
    if not same:
        print(f"table {name}: differs from tables/table_{name}.csv")
    ok &= same
print("tables", ", ".join(make_tables.T_OUT), "recomputed from results/")

print("SMOKE TEST", "PASSED" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
