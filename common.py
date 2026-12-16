"""Shared helpers for step1.py-step4.py: data loading, features, plotting and paths."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
OUT_DIR = Path("outputs")

CLASS_NAMES = ["active payload", "dead payload", "rocket body", "fragment"]
CLASS_COLORS = dict(zip(CLASS_NAMES, sns.color_palette("colorblind", 4)))


def set_plot_style():
    """Use one plot style for every figure: seaborn darkgrid."""
    sns.set_theme(style="darkgrid", context="notebook")


def save_figure(fig, name):
    """Save a figure to figures/<name>.png and close it."""
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


REBOOST_THRESHOLD_KM = 0.4  # daily rise of a that counts as a re-boost: middle of the gap in figure 1.2b
FEATURE_NAMES = ["mean a [km]", "decay rate [m/day]", "re-boosts", "mean drag [m^2/kg]"]


def compute_features(series, day, reboost_threshold_km=REBOOST_THRESHOLD_KM):
    """Return the four step-1 features of each object as an (objects, 4) array:
    mean of a, slope of a against the day in m/day, number of re-boosts, mean drag term."""
    a = series[:, 0, :].astype(np.float64)
    drag = series[:, 2, :].astype(np.float64)
    mean_a = a.mean(axis=1)
    # least-squares slope of a against the day, for all objects at once
    t = day - day.mean()
    decay_rate = (a - mean_a[:, None]) @ t / np.sum(t**2) * 1000  # km/day -> m/day
    n_reboosts = np.sum(np.diff(a, axis=1) > reboost_threshold_km, axis=1)
    mean_drag = drag.mean(axis=1)
    return np.column_stack([mean_a, decay_rate, n_reboosts, mean_drag])


DRAG_THRESHOLD = 0.06  # m^2/kg: fragments and the other classes are equally common here, see step 1.3


def find_candidates(features, label, drag_threshold=DRAG_THRESHOLD):
    """Find the objects whose label looks wrong (used in steps 1, 3).

    Four rules: an active payload with no re-boost, another class with a re-boost,
    a fragment with mean drag below the threshold, another class with mean drag above it.
    Returns a boolean mask of the candidates and a dict with the mask of each rule.
    Test objects (label -1) are never candidates."""
    active, fragment = CLASS_NAMES.index("active payload"), CLASS_NAMES.index("fragment")
    reboosts, drag = features[:, 2], features[:, 3]
    labelled = label >= 0
    rules = {
        "active payload with no re-boost": (label == active) & (reboosts == 0),
        "other class with a re-boost": labelled & (label != active) & (reboosts >= 1),
        "fragment with low drag": (label == fragment) & (drag < drag_threshold),
        "other class with high drag": labelled & (label != fragment) & (drag > drag_threshold),
    }
    return np.any(list(rules.values()), axis=0), rules


def build_inputs(series, is_train):
    """Return the model inputs of steps 2-4: one row of 3*128 numbers
    per object (the 128 values of a, then of e, then of the drag term), every column
    standardised with the mean and standard deviation of the training objects."""
    X = series.reshape(len(series), -1).astype(np.float64)
    mean = X[is_train].mean(axis=0)
    std = X[is_train].std(axis=0)
    return (X - mean) / std


def ensure_dirs():
    """Create the figures/ and outputs/ folders if they do not exist yet."""
    FIG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)


def load_learning_set():
    """Return the learning set as a dict of arrays (series, label, split, object_id, class_names, ...)."""
    data = np.load(DATA_DIR / "learning_set.npz")
    return {key: data[key] for key in data.files}


def load_catalogue():
    """Return the catalogue as a pandas DataFrame, one row per element set."""
    return pd.read_csv(DATA_DIR / "catalogue.csv")


def report(name, value):
    """Print one key result on its own line, e.g. '>> Best C: 1'."""
    print(f">> {name}: {value}")
