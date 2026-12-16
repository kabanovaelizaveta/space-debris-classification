"""Step 1: data exploration, hand-made features and suspicious labels.

Run time: about 20 seconds.
Run from the top folder of the project:  python step1.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from common import (ensure_dirs, load_learning_set, report,
                    set_plot_style, save_figure, CLASS_COLORS,
                    compute_features, FEATURE_NAMES, REBOOST_THRESHOLD_KM,
                    find_candidates, DRAG_THRESHOLD, build_inputs)

SEED = 0
rng = np.random.default_rng(SEED)

def main():
    """Step 1: print the key results and save the figures."""

    ensure_dirs()
    set_plot_style()

    data = load_learning_set()

    split = data["split"]    # which part each object is in: 0 train, 1 validation, 2 test
    label = data["label"]    # class of each object: 0, 1, 2, 3 , and -1 = hidden for test

    split_names = list(data["split_names"])
    class_names = data["class_names"]

    # ------------- 1.1 Dataset overview and majority-class baseline -------------

    # number of objects in each split
    split_ids = {name: split_names.index(name) for name in ("train", "validation", "test")}
    report("Training objects", int(np.sum(split == split_ids["train"])))
    report("Validation objects", int(np.sum(split == split_ids["validation"])))
    report("Test objects", int(np.sum(split == split_ids["test"])))

    # class frequencies in the training and validation sets
    for name in ("train", "validation"):
        labels_here = label[split == split_ids[name]]
        counts = np.bincount(labels_here, minlength=len(class_names))
        print(f"\nClass frequencies in {name} ({len(labels_here)} objects):")
        for cls, n in zip(class_names, counts):
            print(f"  {cls:15s} {n:5d}  ({n / len(labels_here) * 100:.1f}%)")

    # majority-class baseline, evaluated on the validation set
    y_train = label[split == split_ids["train"]]
    y_val = label[split == split_ids["validation"]]

    # the only "training" is finding the most common class in train
    majority_class = np.argmax(np.bincount(y_train, minlength=len(class_names)))
    print(f"\nMajority class in train: {class_names[majority_class]}")

    # same prediction for every validation object
    y_pred = np.full(len(y_val), majority_class)

    # accuracy = share of validation objects where the prediction matches the file label
    accuracy = np.mean(y_pred == y_val)

    # balanced accuracy = accuracy inside each class, then the plain mean of the 4 numbers
    per_class = [np.mean(y_pred[y_val == k] == k) for k in range(len(class_names))]
    balanced_accuracy = np.mean(per_class)

    report("Majority-class baseline, validation accuracy", f"{accuracy:.3g}")
    report("Majority-class baseline, validation balanced accuracy", f"{balanced_accuracy:.3g}")

    # data quality: missing values and the range of each channel
    series = data["series"]
    print(f"\nNaN: {np.isnan(series).sum()}, inf: {np.isinf(series).sum()}")
    for i, channel in enumerate(data["channels"]):
        values = series[:, i, :]
        print(f"  {channel:10s} min {values.min():.4g}  median {np.median(values):.4g}  max {values.max():.4g}")
    mean_alt = series[:, 0, :].mean(axis=1) - 6378
    print(f"  mean altitude per object: {mean_alt.min():.0f} to {mean_alt.max():.0f} km")

    # single-day outliers in a: distance from the median of the 5 surrounding days
    a = series[:, 0, :]
    jump = np.abs(a - median_filter(a, size=(1, 5), mode="nearest"))
    print(f"  points of a more than 1 km off their neighbours: {(jump > 1).sum()}")

    # figure 1.1: class frequencies in train and validation
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, name, title in zip(axes, ("train", "validation"), ("Training set", "Validation set")):
        y = label[split == split_ids[name]]
        counts = np.bincount(y, minlength=len(class_names))
        bars = ax.bar(class_names, counts, color=[CLASS_COLORS[c] for c in class_names], width=0.7)
        ax.bar_label(bars, padding=3)
        ax.set_ylim(0, counts.max() * 1.12)  # room for the numbers above the bars
        ax.set_title(f"{title} (N = {len(y)})")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of objects")
    fig.suptitle("Class frequencies in the training and validation sets", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "1.1")

    # ------------- 1.2 Time series and hand-made features -------------

    # figure 1.2a: a, e and drag against the day for 3 random training objects of each class
    day = data["day"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for k, cls in enumerate(class_names):
        candidates = np.flatnonzero((split == split_ids["train"]) & (label == k))
        chosen = rng.choice(candidates, size=3, replace=False)
        print(f"Objects plotted for {cls}: {data['object_id'][chosen]}")
        for j, i in enumerate(chosen):
            style = dict(color=CLASS_COLORS[cls], lw=1.2, label=cls if j == 0 else None)
            # a relative to day 0, so a ~1 km re-boost is visible next to the decay
            axes[0].plot(day, series[i, 0] - series[i, 0, 0], **style)
            axes[1].plot(day, series[i, 1], **style)
            axes[2].plot(day, series[i, 2], **style)
    axes[0].set_ylim(-4, 1)  
    axes[0].set_ylabel(r"$a - a_{\mathrm{day\,0}}$ [km]")
    axes[1].set_ylabel("Eccentricity $e$")
    axes[1].set_yscale("log")
    axes[2].set_ylabel(r"Drag term $\beta$ [m$^2$/kg]")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Day")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False)
    fig.suptitle("Semi-major axis, eccentricity and drag term of example objects", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig, "1.2a")

    # figure 1.2b: daily rises of a, to choose the re-boost threshold
    daily_change = np.diff(series[:, 0, :].astype(np.float64), axis=1)
    bins = np.arange(0, 1.3, 0.05)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, cls in enumerate(class_names):
        rises = daily_change[label == k]
        ax.hist(rises[rises > 0], bins=bins, histtype="step", lw=1.8, color=CLASS_COLORS[cls], label=cls) # type: ignore
    ax.axvline(REBOOST_THRESHOLD_KM, color="black", ls="--", lw=1.2,
               label=f"threshold = {REBOOST_THRESHOLD_KM} km")
    ax.set_yscale("log")  # the noise has ~100x more days than the re-boosts
    ax.set_xlabel("Daily rise of $a$ [km]")
    ax.set_ylabel("Number of days")
    ax.set_title("Daily rises of the semi-major axis (labelled objects)", fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, "1.2b")

    # the gap that justifies the threshold: largest noise rise vs smallest re-boost
    rises = daily_change[daily_change > 0]
    below = rises[rises < REBOOST_THRESHOLD_KM]
    above = rises[rises > REBOOST_THRESHOLD_KM]
    print(f"\nDaily rises of a: {len(below)} below the threshold (largest {below.max():.3f} km), "
          f"{len(above)} above (smallest {above.min():.3f} km)")

    # the four features of every object 
    features = compute_features(series, day)
    print("\nMedian of each feature by class (labelled objects):")
    for k, cls in enumerate(class_names):
        medians = np.median(features[label == k], axis=0)
        print(f"  {cls:15s} " + "  ".join(f"{n} = {m:.4g}" for n, m in zip(FEATURE_NAMES, medians)))

    # figure 1.2c: pairs of features, to show which classes each one separates and why
    altitude = features[:, 0] - 6378  # km above the ground
    decay, reboosts, drag = features[:, 1], features[:, 2], features[:, 3]
    jitter = rng.uniform(-0.25, 0.25, len(reboosts))  # spread the integer counts so points do not overlap
    panels = [
        (altitude, decay, "Mean altitude [km]", "Decay rate [m/day]", "(a) Decay rate grows at low altitude"),
        (drag, decay, r"Mean drag term $\beta$ [m$^2$/kg]", "Decay rate [m/day]", r"(b) Decay rate grows with $\beta$"),
        (reboosts + jitter, decay, "Number of re-boosts", "Decay rate [m/day]", "(c) Re-boosts keep active payloads up"),
        (altitude, drag, "Mean altitude [km]", r"Mean drag term $\beta$ [m$^2$/kg]", r"(d) Fragments have the largest $\beta$"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (x, y, xlabel, ylabel, title) in zip(axes.flat, panels):
        for k, cls in enumerate(class_names):
            mask = label == k
            ax.scatter(x[mask], y[mask], s=6, alpha=0.5, color=CLASS_COLORS[cls], label=cls, edgecolors="none")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_yscale("symlog", linthresh=1)  # decay spans 0 to hundreds of m/day
    axes[0, 1].set_xscale("log")
    axes[1, 1].set_yscale("log")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4,
               frameon=False, markerscale=3)
    fig.suptitle("Features of the labelled objects, by class", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig, "1.2c")

    # ------------- 1.3 Candidates for wrong labels -------------

    # figure 1.3: one histogram per class for each feature, to see where each class lives
    hist_panels = [
        (altitude, np.linspace(350, 1150, 41), "Mean altitude [km]", "(a) Mean altitude"),
        (decay, np.concatenate([-np.logspace(np.log10(1500), 0, 22), np.linspace(-0.75, 1, 8)]),
         "Decay rate [m/day]", "(b) Decay rate"),
        (reboosts, np.arange(-0.5, reboosts.max() + 1.5, 1), "Number of re-boosts", "(c) Re-boosts"),
        (drag, np.logspace(np.log10(0.007), np.log10(2), 36),
         r"Mean drag term $\beta$ [m$^2$/kg]", r"(d) Mean drag term"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (x, bins, xlabel, title) in zip(axes.flat, hist_panels):
        for k, cls in enumerate(class_names):
            ax.hist(x[label == k], bins=bins, histtype="step", lw=1.6, color=CLASS_COLORS[cls], label=cls)  # type: ignore
        ax.set_yscale("log")  # the few objects in another class's range would be invisible on a linear axis
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of objects")
        ax.set_title(title, fontsize=11)
    axes[0, 1].set_xscale("symlog", linthresh=1)
    axes[0, 1].set_xlim(-1500, 1)
    axes[1, 1].set_xscale("log")
    # dashed lines: where the rules for wrong-label candidates cut
    axes[1, 0].axvline(0.5, color="black", ls="--", lw=1.2)
    axes[1, 1].axvline(DRAG_THRESHOLD, color="black", ls="--", lw=1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False)
    fig.suptitle("Feature histograms by class (labelled objects)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig, "1.3")

    # the drag threshold: where fragments stop being outnumbered by the other classes
    is_fragment = label == list(class_names).index("fragment")
    drag_bins = hist_panels[3][1]
    n_fragment = np.histogram(drag[is_fragment], drag_bins)[0]
    n_other = np.histogram(drag[(label >= 0) & ~is_fragment], drag_bins)[0]
    print("\nObjects per bin of mean drag [m^2/kg]:")
    for lo, hi, nf, no in zip(drag_bins[:-1], drag_bins[1:], n_fragment, n_other):
        if 0.035 < lo < 0.1:
            print(f"  {lo:.3f}-{hi:.3f}  fragment {nf:3d}  other classes {no:3d}")

    # candidates for wrong labels, counted once even if several rules catch them
    candidates, rules = find_candidates(features, label)
    print("\nCandidates for wrong labels, by rule:")
    for name, mask in rules.items():
        print(f"  {name:32s} {mask.sum()}")
    report("Candidates for wrong labels", int(candidates.sum()))
    report("Fraction of labelled objects that are candidates", f"{candidates.sum() / np.sum(label >= 0):.3g}")

    # the total hardly depends on the exact drag threshold
    for t in (0.05, 0.06, 0.07, 0.08):
        print(f"  drag threshold {t}: {find_candidates(features, label, drag_threshold=t)[0].sum()} candidates")

    # active payloads with no re-boost: do they fall like the working ones?
    is_active = label == list(class_names).index("active payload")
    boosted = is_active & (reboosts >= 1)
    no_boost = rules["active payload with no re-boost"]
    fastest = decay[boosted].min()
    slow = no_boost & (decay >= fastest)
    print(f"\nActive payloads with re-boosts fall at most {-fastest:.3g} m/day, "
          f"at {altitude[boosted].min():.0f}-{altitude[boosted].max():.0f} km")
    print(f"Active payloads with no re-boost: {np.sum(no_boost & (decay < fastest))} fall faster, "
          f"{slow.sum()} not faster (at {altitude[slow].min():.0f}-{altitude[slow].max():.0f} km)")

    # ------------- 1.4 Model inputs -------------

    # input vectors for steps 2 and 3, standardised with training-set statistics only
    is_train = split == split_ids["train"]
    X = build_inputs(series, is_train)
    print(f"\nInput vectors: {X.shape}")
    # reshape keeps the channel order: columns 128-255 must be e
    print(f"  columns 128-255 are e: {np.array_equal(series.reshape(len(series), -1)[:, 128:256], series[:, 1, :])}")
    for name in ("train", "validation", "test"):
        part = X[split == split_ids[name]]
        print(f"  {name:10s} column means {part.mean(axis=0).min():.3f} to {part.mean(axis=0).max():.3f}, "
              f"stds {part.std(axis=0).min():.3f} to {part.std(axis=0).max():.3f}")



if __name__ == "__main__":
    main()