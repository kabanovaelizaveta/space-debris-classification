"""Step 3: neural network (MLP) with and without weight decay, training on noisy
labels, and objects whose label looks wrong.

Run time: about 6 minutes.
Run from the top folder of the project:  python step3.py
"""
SEED = 0  # used for every random number generator in this script

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
from matplotlib.lines import Line2D
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss

from common import (ensure_dirs, load_learning_set, report,
                    set_plot_style, save_figure, build_inputs,
                    compute_features, find_candidates, CLASS_COLORS, FEATURE_NAMES, OUT_DIR,
                    DRAG_THRESHOLD)

rng = np.random.default_rng(SEED)

N_EPOCHS = 2000
RECORD_EVERY = 10  # epochs between two points of the learning curves


def main():
    """Step 3: print the key results, save the figures and the output files."""
    ensure_dirs()
    set_plot_style()

    data = load_learning_set()
    split, label = data["split"], data["label"]
    split_names = list(data["split_names"])
    is_train = split == split_names.index("train")
    is_val = split == split_names.index("validation")

    # inputs of step 1.4, the same as in step 2
    X = build_inputs(data["series"], is_train)
    X_train, y_train = X[is_train], label[is_train]
    X_val, y_val = X[is_val], label[is_val]
    classes = np.arange(len(data["class_names"]))

    # ------------- 3.1 Two networks: with and without weight decay -------------

    # two networks that differ only in weight decay; each gets its own RandomState(SEED),
    # so both start from the same weights and see the same order of mini-batches.
    # A RandomState object (not the integer) keeps its state between partial_fit calls,
    # so the mini-batches are reshuffled every epoch
    alphas = {"no weight decay": 0.0, "weight decay": 1.0}
    nets = {name: MLPClassifier(hidden_layer_sizes=(256, 128), alpha=alpha, batch_size=200,
                                learning_rate_init=1e-3, random_state=np.random.RandomState(SEED))
            for name, alpha in alphas.items()}
    
    # partial_fit, not fit: one call = one epoch of Adam, so the networks can be measured
    epochs = np.arange(RECORD_EVERY, N_EPOCHS + 1, RECORD_EVERY)
    train_acc = {name: [] for name in nets}
    val_bacc = {name: [] for name in nets}
    train_loss = {name: [] for name in nets}
    val_loss = {name: [] for name in nets}
    for epoch in range(1, N_EPOCHS + 1):
        for name, net in nets.items():
            net.partial_fit(X_train, y_train, classes=classes)
            if epoch % RECORD_EVERY == 0:
                # class probabilities give both the predicted class and the cross-entropy loss
                p_train, p_val = net.predict_proba(X_train), net.predict_proba(X_val)
                train_acc[name].append(np.mean(p_train.argmax(axis=1) == y_train))
                val_bacc[name].append(balanced_accuracy_score(y_val, p_val.argmax(axis=1)))
                train_loss[name].append(log_loss(y_train, p_train, labels=classes))
                val_loss[name].append(log_loss(y_val, p_val, labels=classes))
    train_acc, val_bacc, train_loss, val_loss = (
        {name: np.array(v) for name, v in curves.items()}
        for curves in (train_acc, val_bacc, train_loss, val_loss))

    report("Final training accuracy, no weight decay", f"{train_acc['no weight decay'][-1]:.3g}")
    report("Final training accuracy, weight decay", f"{train_acc['weight decay'][-1]:.3g}")

    # do the drops of the accuracy come with jumps of the loss?
    print("\nLargest drops of the training accuracy (between two neighbouring points):")
    for name in nets:
        acc, loss = train_acc[name], train_loss[name]
        for i in np.argsort(np.diff(acc))[:3]:
            after = min(i + 2, len(acc) - 1)
            print(f"  {name:16s} epoch {epochs[i]} -> {epochs[i + 1]}: "
                  f"accuracy {acc[i]:.3f} -> {acc[i + 1]:.3f}, loss {loss[i]:.3f} -> {loss[i + 1]:.3f}; "
                  f"epoch {epochs[after]}: accuracy {acc[after]:.3f}")
        r = np.corrcoef(np.diff(acc), np.diff(loss))[0, 1]
        print(f"  {name:16s} correlation of the changes of accuracy and loss: {r:+.3f}")

    # ------------- 3.2 Noisy labels and the best epoch -------------

    # a model that does not learn the wrong labels should reach about 1 - fraction of candidates of step 1
    features = compute_features(data["series"], data["day"])
    candidates, _ = find_candidates(features, label)
    print(f"\n1 - fraction of wrong-label candidates (step 1): {1 - candidates[label >= 0].mean():.3f} (all labelled objects), "
          f"{1 - candidates[is_train].mean():.3f} (training objects)")
    for name in nets:
        print(f"  {name:16s} training accuracy at the last epoch: {train_acc[name][-1]:.3f}")

    # highest validation balanced accuracy of each network, and how the curve goes after it
    best = {name: int(np.argmax(val_bacc[name])) for name in nets}
    print("\nHighest validation balanced accuracy:")
    for name, i in best.items():
        after = val_bacc[name][i + 1:]
        print(f"  {name:16s} {val_bacc[name][i]:.3f} at epoch {epochs[i]}; "
              f"after it: mean {after.mean():.3f}, last epoch {val_bacc[name][-1]:.3f}")

    # validation loss: does the network grow more confident in its mistakes after its best epoch?
    print("\nValidation cross-entropy loss:")
    for name, i in best.items():
        j = int(np.argmin(val_loss[name]))
        print(f"  {name:16s} at the best epoch {val_loss[name][i]:.3f}, at the last epoch {val_loss[name][-1]:.3f}; "
              f"lowest {val_loss[name][j]:.3f} at epoch {epochs[j]}")
    report("Best validation balanced accuracy, no weight decay", f"{val_bacc['no weight decay'][best['no weight decay']]:.3g}")
    report("Epoch of the best validation score, no weight decay", int(epochs[best["no weight decay"]]))
    report("Best validation balanced accuracy, weight decay", f"{val_bacc['weight decay'][best['weight decay']]:.3g}")
    report("Epoch of the best validation score, weight decay", int(epochs[best["weight decay"]]))

    # figure 3.1: accuracy (top) and cross-entropy loss (bottom) of both networks
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    panels = [
        (train_acc, "Training accuracy", "(a) Training set: accuracy"),
        (val_bacc, "Validation balanced accuracy", "(b) Validation set: balanced accuracy"),
        (train_loss, "Training cross-entropy loss", "(c) Training set: loss"),
        (val_loss, "Validation cross-entropy loss", "(d) Validation set: loss"),
    ]
    for ax, (curves, ylabel, title) in zip(axes.flat, panels):
        for name in nets:
            ax.plot(epochs, curves[name], lw=1.4, label=name)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
    # dashed lines: the epoch of the highest validation balanced accuracy of each network (3.2)
    for ax in (axes[0, 1], axes[1, 1]):
        for line, name in zip(ax.get_lines(), nets):
            ax.axvline(epochs[best[name]], color=line.get_color(), ls="--", lw=1.2)
    # loss on a log scale, but with plain numbers on the y axis
    for ax, ticks in zip(axes[1], ([0.05, 0.1, 0.2, 0.5], [0.6, 0.8, 1, 1.5, 2])):
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Epoch")
    # one legend for all four panels
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.suptitle("Learning curves of the neural network", fontweight="bold", y=1.05)
    fig.tight_layout()
    save_figure(fig, "3.1")

    # ------------- 3.3 Comparison with the linear classifier -------------

    # the validation score jumps from one point to the next, so average over the last 500 epochs
    last = epochs > N_EPOCHS - 500
    mean_last = {name: val_bacc[name][last].mean() for name in nets}
    report("Validation balanced accuracy, mean of last 500 epochs, no weight decay", f"{mean_last['no weight decay']:.3g}")
    report("Validation balanced accuracy, mean of last 500 epochs, weight decay", f"{mean_last['weight decay']:.3g}")

    # linear classifier of step 2.1 at the chosen C = 1, refitted here on the same inputs
    linear = LogisticRegression(C=1, class_weight="balanced", max_iter=10000, random_state=SEED)
    linear.fit(X_train, y_train)
    linear_bacc = balanced_accuracy_score(y_val, linear.predict(X_val))
    print(f"\nValidation balanced accuracy: linear classifier (C = 1) {linear_bacc:.3f}")
    for name in nets:
        print(f"  {name:16s} mean over the last 500 epochs {mean_last[name]:.3f}, "
              f"std {val_bacc[name][last].std():.3f}")

    # ------------- 3.4 Objects whose label looks wrong -------------

    # training and validation objects whose given label differs from the prediction
    # of the network with weight decay at the last epoch
    class_names = data["class_names"]
    labelled = is_train | is_val
    pred = np.full(len(label), -1)
    pred[labelled] = nets["weight decay"].predict(X[labelled])
    wrong = labelled & (pred != label)
    print(f"\nObjects misclassified by the network with weight decay: {wrong.sum()} "
          f"({(wrong & is_train).sum()} training, {(wrong & is_val).sum()} validation); "
          f"{(wrong & candidates).sum()} of them are wrong-label candidates of step 1")
    print(pd.crosstab(class_names[label[wrong]], class_names[pred[wrong]],
                      rownames=["given label"], colnames=["predicted"]).to_string())

    # figure 3.4: step-1 features of the misclassified objects (points, coloured by the predicted
    # class) beside all labelled objects with the same given label (boxes); one row per given label
    scales = [("linear", {}), ("symlog", {"linthresh": 1}), ("linear", {}), ("log", {})]
    fig, axes = plt.subplots(4, 4, figsize=(13, 12))
    for k, cls in enumerate(class_names):
        same = labelled & (label == k)
        mis = same & wrong
        for j, (ax, (scale, kwargs)) in enumerate(zip(axes[k], scales)):
            ax.boxplot(features[same, j], positions=[0], widths=0.5,
                       flierprops=dict(marker=".", markersize=2, markeredgecolor="grey"))
            jitter = rng.uniform(-0.15, 0.15, mis.sum())  # spread the points sideways so they do not overlap
            ax.scatter(1 + jitter, features[mis, j], s=14, edgecolors="none",
                       c=[CLASS_COLORS[class_names[p]] for p in pred[mis]])
            ax.set_yscale(scale, **kwargs)
            ax.set_xticks([0, 1], [f"all ({same.sum()})", f"misclassified ({mis.sum()})"])
            if k == 0:
                ax.set_title(FEATURE_NAMES[j], fontsize=11)
            if j == 0:
                ax.set_ylabel(f"Given label: {cls}")
    handles = [Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c], label=f"predicted {c}")
               for c in class_names]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False)
    fig.suptitle("Step-1 features of the objects misclassified by the network with weight decay",
                 fontweight="bold", y=1.04)
    fig.tight_layout()
    save_figure(fig, "3.4")

    # who is wrong: the label, if the object breaks a rule of step 1 for its given label but not
    # for the predicted class (its features fit the prediction); otherwise the model
    candidates_pred, _ = find_candidates(features, pred)
    label_wrong = wrong & candidates & ~candidates_pred
    print(f"\nMisclassified objects: {wrong.sum()}")
    print(f"  features fit the given label (model error): {(wrong & ~candidates).sum()}")
    print(f"  features fit neither the given label nor the prediction: {(wrong & candidates & candidates_pred).sum()}")
    print(f"  features fit the prediction, not the given label (label wrong): {label_wrong.sum()}")
    print(pd.crosstab(class_names[label[label_wrong]], class_names[pred[label_wrong]],
                      rownames=["given label"], colnames=["correct class"]).to_string())

    # suspect_labels.csv: the objects whose label I find wrong, with the class I find correct
    suspects = pd.DataFrame({"object_id": data["object_id"][label_wrong],
                             "predicted_class": class_names[pred[label_wrong]]})
    suspects.to_csv(OUT_DIR / "suspect_labels.csv", index=False)
    report("Objects with a suspect label", len(suspects))

    # ------------- 3.5 Test predictions -------------

    # predict every test object with the network with weight decay (last epoch)
    is_test = split == split_names.index("test")
    test_pred = nets["weight decay"].predict(X[is_test])
    predictions = pd.DataFrame({"object_id": data["object_id"][is_test],
                                "predicted_class": class_names[test_pred]})
    predictions.to_csv(OUT_DIR / "test_predictions_network.csv", index=False)
    print(f"\nTest predictions of the network ({len(predictions)} objects):")
    print(predictions["predicted_class"].value_counts().to_string())

    # no test labels: compare with the linear classifier of 3.3 instead
    linear_test = linear.predict(X[is_test])
    print(f"Test objects where the network and the linear classifier agree: "
          f"{np.mean(test_pred == linear_test):.3f}")

    # test objects where the two models disagree, with their step-1 features
    disagree = pd.DataFrame({"object_id": data["object_id"][is_test],
                             "linear": class_names[linear_test],
                             "network": class_names[test_pred]})
    for j, name in enumerate(FEATURE_NAMES):
        disagree[name] = features[is_test, j]
    disagree = disagree[disagree["linear"] != disagree["network"]].sort_values(["linear", "network"])
    print(f"\nTest objects where the models disagree ({len(disagree)}):")
    print(disagree.round(3).to_string(index=False))
    pairs = disagree.groupby(["linear", "network"])
    print("\nNumber and median features per pair (linear -> network):")
    print(pairs[FEATURE_NAMES].median().round(3).assign(n=pairs.size()).to_string())

    # figure 3.5: mean drag of each test object where the two models disagree, grouped by
    # the pair of predictions, beside the drag threshold of the rules of step 1
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (_, group) in enumerate(pairs):
        jitter = rng.uniform(-0.15, 0.15, len(group))  # spread the points sideways
        ax.scatter(i + jitter, group[FEATURE_NAMES[3]], s=18, color="tab:blue", edgecolors="none")
    ax.axhline(DRAG_THRESHOLD, color="black", ls="--", lw=1,
               label=f"drag threshold of step 1 ({DRAG_THRESHOLD} m$^2$/kg)")
    ax.set_yscale("log")
    ax.set_xticks(range(len(pairs)), [f"{lin}\n{net}\n({len(g)} objects)"  # type: ignore
                                      for (lin, net), g in pairs], fontsize=9)
    ax.set_xlabel("Predicted class: linear classifier (first line), network (second line)")
    ax.set_ylabel("mean drag [m$^2$/kg]")
    ax.set_title("Mean drag of the test objects where the linear classifier\n"
                 "and the network with weight decay disagree (one point per object)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    save_figure(fig, "3.5")

if __name__ == "__main__":
    main()
