"""
read_real.py -- Parser for the real LaFeO3 data (Recoil/NORMOS-style export).

File layout, established by inspection:
  lines 0-5   blank
  line  6-7   integer header: n_channels, flags..., n_something
  line  8-9   float header: 0, temperature(K), counts_min, counts_max,
              n_channels, centroid_channel, velocity_per_channel, ...
  line 10+    two columns: velocity (mm/s), absorption

Per annealing temperature directory the files are:
  'LFO xxxx.txt' / 'ex.txt' : measured spectrum
  'Th LFO xxxx.txt'         : total fitted curve
  'a.txt', 'b.txt'          : individual fitted sub-spectra
  'parout.txt'              : simulated-annealing log of the fit
"""

import os
import re
import numpy as np


def read_spectrum(path):
    """Return (velocity, absorption, header_dict)."""
    raw = open(path, encoding="latin-1").read().splitlines()
    lines = [l.rstrip() for l in raw if l.strip()]

    nums, data_start = [], None
    for i, l in enumerate(lines):
        toks = l.split()
        if len(toks) == 2:
            try:
                float(toks[0]), float(toks[1])
                data_start = i
                break
            except ValueError:
                pass
        nums.extend(toks)

    v, y = [], []
    for l in lines[data_start:]:
        t = l.split()
        if len(t) == 2:
            try:
                v.append(float(t[0])); y.append(float(t[1]))
            except ValueError:
                pass

    head = {}
    floats = []
    for tok in nums:
        try:
            floats.append(float(tok))
        except ValueError:
            pass
    if len(floats) > 12:
        head = dict(n_channels=int(floats[0]), temperature_K=floats[10],
                    counts_lo=floats[11], counts_hi=floats[12])
    return np.array(v), np.array(y), head


def read_parout(path):
    """Return (best_chi2, best_local_params) from the annealing log."""
    txt = open(path, encoding="latin-1").read()
    blocks = txt.split("ineal =")
    best_chi, best_p, chis = np.inf, None, []
    for b in blocks[1:]:
        m = re.search(r"this chi\^2 =\s*([\d.\-Ee+]+)", b)
        p = re.search(r"local\s*=\s*([^\n\r]+)", b)
        if not m:
            continue
        chi = float(m.group(1))
        chis.append(chi)
        if p and chi < best_chi:
            best_chi = chi
            best_p = [float(x) for x in p.group(1).split()]
    return best_chi, best_p, np.array(chis)


def load_all(root):
    """Load every annealing-temperature folder found under root."""
    out = {}
    for d in sorted(os.listdir(root), key=lambda s: (not s.isdigit(), s)):
        sub = os.path.join(root, d)
        if not os.path.isdir(sub):
            continue
        files = os.listdir(sub)
        meas = "ex.txt" if "ex.txt" in files else None
        theo = next((f for f in files if f.lower().startswith("th ")), None)
        if meas is None:
            continue
        v, y, h = read_spectrum(os.path.join(sub, meas))
        entry = dict(velocity=v, measured=y, header=h, name=d)
        if theo:
            _, yt, _ = read_spectrum(os.path.join(sub, theo))
            entry["fitted"] = yt
        for comp in ("a.txt", "b.txt"):
            if comp in files:
                _, yc, _ = read_spectrum(os.path.join(sub, comp))
                entry[comp[0]] = yc
        if "parout.txt" in files:
            chi, p, chis = read_parout(os.path.join(sub, "parout.txt"))
            entry.update(best_chi2=chi, best_params=p, all_chi2=chis)
        out[d] = entry
    return out
