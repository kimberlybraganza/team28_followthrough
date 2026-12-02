"""Loaders for public datasets. See data/README.md for download links."""
import pandas as pd


def load_ieee_strokes(path):
    """IEEE DataPort tennis stroke inertial data (wrist, 50 Hz).
    TODO: adjust column names after download; return a DataFrame with a 'stroke' label."""
    return pd.read_csv(path)


def load_match_charting(path):
    """Jeff Sackmann Match Charting Project (pro shot sequences) for shot-mix comparison."""
    return pd.read_csv(path, low_memory=False)
