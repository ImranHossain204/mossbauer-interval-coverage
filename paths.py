"""Locations of the archived spectra, relative to this repository."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SPECTRA = os.path.join(ROOT, "spectra")


def spec(*parts):
    """Path inside spectra/, e.g. spec('LaFeO3_600', 'ex.txt')."""
    return os.path.join(SPECTRA, *parts)
