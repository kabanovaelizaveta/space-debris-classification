"""Step 2: linear classifier (logistic regression), what its weights learn,
and own gradient descent with Nesterov momentum.

Run time: about 1.5 minutes.
Run from the top folder of the project:  python step2.py
"""
SEED = 0  # used for every random number generator in this script

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from common import (ensure_dirs, load_learning_set, report,
                    set_plot_style, save_figure, build_inputs, CLASS_COLORS,
                    compute_features, FEATURE_NAMES, OUT_DIR)

rng = np.random.default_rng(SEED)


def loss(W, b, X, y, C):
    """Loss J: class-weighted mean cross-entropy plus the L2 penalty ||W||^2 / (2 C N)."""
    N = len(y)
    s = (N / (4 * np.bincount(y, minlength=4)))[y]       # weight s_n of each object
    Z = X @ W + b                                        # logits, one row per object
    Z = Z - Z.max(axis=1, keepdims=True)                 # shift so exp does not overflow
    log_p = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))   # log of the softmax
    ce = -log_p[np.arange(N), y]                         # cross-entropy of each object
    return np.mean(s * ce) + np.sum(W ** 2) / (2 * C * N)


def gradient(W, b, X, y, C):
    """Gradient of J with respect to W and b."""
    N = len(y)
    s = (N / (4 * np.bincount(y, minlength=4)))[y]          # weight s_n of each object
    Z = X @ W + b
    Z = Z - Z.max(axis=1, keepdims=True)                    # shift so exp does not overflow
    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)    # softmax probabilities, rows p_n
    Y = np.eye(4)[y]                                        # one-hot labels, rows y_n
    R = s[:, None] * (P - Y)                                # s ⊙ (P - Y): row n times s_n
    return X.T @ R / N + W / (C * N), R.sum(axis=0) / N


def curvature(W, b, X, y, C, rng, n_iter=100, eps=1e-6):
    """Largest eigenvalue L of the Hessian of J at (W, b): power iteration, with the product
    of the Hessian and a vector taken as a finite difference of the gradient.
    Returns L and the norm of Hv at each iteration."""
    vW, vb = rng.standard_normal(W.shape), rng.standard_normal(b.shape)   # random start v
    history = []
    for _ in range(n_iter):
        norm = np.sqrt(np.sum(vW ** 2) + np.sum(vb ** 2))
        uW, ub = vW / norm, vb / norm                                     # v of length 1
        gW_plus, gb_plus = gradient(W + eps * uW, b + eps * ub, X, y, C)
        gW_minus, gb_minus = gradient(W - eps * uW, b - eps * ub, X, y, C)
        vW, vb = (gW_plus - gW_minus) / (2 * eps), (gb_plus - gb_minus) / (2 * eps)   # Hv
        history.append(np.sqrt(np.sum(vW ** 2) + np.sum(vb ** 2)))                  # ||Hv||
    return history[-1], np.array(history)


def gradient_descent(X, y, C, eta, n_steps, J_star):
    """Plain gradient descent on J from W = 0, b = 0 with a fixed learning rate eta.
    Returns J - J_star after each step."""
    W, b = np.zeros((X.shape[1], 4)), np.zeros(4)
    gap = np.empty(n_steps)
    for k in range(n_steps):
        gW, gb = gradient(W, b, X, y, C)
        W, b = W - eta * gW, b - eta * gb          # step against the gradient
        gap[k] = loss(W, b, X, y, C) - J_star
    return gap


def nesterov(X, y, C, eta, momentum, n_steps, J_star):
    """Gradient descent on J with Nesterov's momentum from W = 0, b = 0: the velocity
    v <- momentum v - eta grad J(W + momentum v), then W <- W + v (the same for b).
    Returns J - J_star after each step."""
    W, b = np.zeros((X.shape[1], 4)), np.zeros(4)
    vW, vb = np.zeros_like(W), np.zeros_like(b)                  # velocity, zero at the start
    gap = np.empty(n_steps)
    for k in range(n_steps):
        gW, gb = gradient(W + momentum * vW, b + momentum * vb, X, y, C)   # at the look-ahead point
        vW, vb = momentum * vW - eta * gW, momentum * vb - eta * gb
        W, b = W + vW, b + vb
        gap[k] = loss(W, b, X, y, C) - J_star
    return gap


def main():
    """Step 2: print the key results, save the figures and the test predictions."""
    ensure_dirs()
    set_plot_style()

    data = load_learning_set()
    split, label = data["split"], data["label"]
    split_names = list(data["split_names"])
    is_train = split == split_names.index("train")
    is_val = split == split_names.index("validation")

    # inputs of step 1.4: 384 numbers per object, standardised with the training set
    X = build_inputs(data["series"], is_train)
    X_train, y_train = X[is_train], label[is_train]
    X_val, y_val = X[is_val], label[is_val]

    # ------------- 2.1 Logistic regression and the choice of C -------------

    # one model per C; balanced class weights because the classes are imbalanced
    C_values = 10.0 ** np.arange(-4, 3)
    models, train_bacc, val_bacc = {}, [], []
    print("Balanced accuracy for each C:")
    for C in C_values:
        model = LogisticRegression(C=C, class_weight="balanced", max_iter=10000, random_state=SEED)
        model.fit(X_train, y_train)
        models[C] = model
        train_bacc.append(balanced_accuracy_score(y_train, model.predict(X_train)))
        val_bacc.append(balanced_accuracy_score(y_val, model.predict(X_val)))
        print(f"  C = {C:<7g} train {train_bacc[-1]:.3f}  validation {val_bacc[-1]:.3f}")

    best = int(np.argmax(val_bacc))
    best_C = C_values[best]
    report("Best C (highest validation balanced accuracy)", f"{best_C:g}")
    report("Validation balanced accuracy at best C", f"{val_bacc[best]:.3g}")
    report("Validation balanced accuracy at C = 100", f"{val_bacc[-1]:.3g}")  # C = 100 is the last value

    # figure 2.1: train and validation balanced accuracy against C
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(C_values, train_bacc, "o-", label="training set")
    ax.plot(C_values, val_bacc, "o-", label="validation set")
    ax.axvline(best_C, color="black", ls="--", lw=1.2, label=f"chosen C = {best_C:g}")
    ax.set_xscale("log")
    ax.set_xlabel("Inverse regularisation strength C")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Logistic regression: balanced accuracy against C", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "2.1")

    # ------------- 2.2 What the weights on a(t) learn -------------

    # weights on a(t): the first 128 inputs, one row per class
    day = data["day"]
    class_names = data["class_names"]
    w_a = models[best_C].coef_[:, :128]
    # weighted sum of a(t) over the 128 days
    weighted_sum = X_train[:, :128] @ w_a.T

    # figure 2.2: weights on a(t) against the day, one line per class
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, cls in enumerate(class_names):
        ax.plot(day, w_a[k], color=CLASS_COLORS[cls], lw=1.6, label=cls)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Day")
    ax.set_ylabel("Weight on standardised $a(t)$")
    ax.set_title(f"Weights of the logistic regression on $a(t)$ (C = {best_C:g})", fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, "2.2a")

    # shape of each line: first and last weights, and how close it is to a straight line in the day
    print("\nWeights on a(t) at the chosen C:")
    for k, cls in enumerate(class_names):
        print(f"  {cls:15s} day 0 {w_a[k, 0]:+.2f}  day 127 {w_a[k, -1]:+.2f}  "
              f"correlation with the day {np.corrcoef(w_a[k], day)[0, 1]:+.3f}  "
              f"sum {w_a[k].sum():+.2f}  range {np.ptp(w_a[k]):.2f}")

    # compare it with each feature of step 1 to see which one it resembles
    features_train = compute_features(data["series"][is_train], day)
    print("\nCorrelation of the weighted sum of a(t) with the features of step 1 (training objects):")
    for k, cls in enumerate(class_names):
        corr = [np.corrcoef(weighted_sum[:, k], features_train[:, j])[0, 1] for j in range(len(FEATURE_NAMES))]
        print(f"  {cls:15s} " + "  ".join(f"{n}: {c:+.3f}" for n, c in zip(FEATURE_NAMES, corr)))

    # the feature it resembles, checked with the dead-payload weights
    dead = list(class_names).index("dead payload")
    report("Feature the weighted sum of a(t) resembles", "decay rate")
    report("Correlation with the decay rate (dead-payload weights)", f"{np.corrcoef(weighted_sum[:, dead], features_train[:, 1])[0, 1]:.3g}") # (strongest correlation)

    # rank correlation (Spearman): less driven by the few objects that fall very fast
    rank_corr = spearmanr(weighted_sum[:, dead], features_train[:, 1]).statistic # type: ignore
    print(f"  rank (Spearman) correlation, dead-payload weights vs decay rate: {rank_corr:+.3f}")

    # why slow objects follow the level: their fall over 128 days vs the spread of a between objects
    decay_train = features_train[:, 1]
    slower_half = decay_train > np.median(decay_train)
    fall_km = np.median(-decay_train[slower_half]) * (day[-1] - day[0]) / 1000
    spread_km = data["series"][is_train, 0, :].std(axis=0).min()
    print(f"  slower half of the objects: median fall over the 128 days - {fall_km:.2f} km; "
          f"spread of a between objects (std, smallest over the days) - {spread_km:.0f} km")

    # figure 2.2b: weighted sum with the dead-payload weights against the decay rate,
    # and with the rocket-body weights (the one that differs) against the mean a; all training objects
    rocket = list(class_names).index("rocket body")
    y_names = class_names[y_train]
    panels = [
        (dead, 1, "Decay rate [m/day]", "(a) Dead-payload weights against the decay rate"),
        (rocket, 0, "Mean $a$ [km]", "(b) Rocket-body weights against the mean $a$"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (k, j, xlabel, title) in zip(axes, panels):
        for cls in class_names:
            mask = y_names == cls
            ax.scatter(features_train[mask, j], weighted_sum[mask, k], s=6, alpha=0.5,
                       color=CLASS_COLORS[cls], label=cls, edgecolors="none")
        r = np.corrcoef(weighted_sum[:, k], features_train[:, j])[0, 1]
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Weighted sum of $a(t)$")
        ax.set_title(f"{title} (r = {r:.3f})", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4,
               frameon=False, markerscale=3)
    fig.suptitle("Weighted sum of $a(t)$ against the features of step 1 (training objects)",
                 fontweight="bold", y=1.08)
    fig.tight_layout()
    save_figure(fig, "2.2b")

    # ------------- 2.3 Own gradient descent and Nesterov momentum -------------

    # check of the loss: at W = 0, b = 0 every class gets 1/4, so J = ln 4
    W0, b0 = np.zeros((X_train.shape[1], 4)), np.zeros(4)
    print(f"\nJ at zero: {loss(W0, b0, X_train, y_train, best_C):.4f}  (ln 4 = {np.log(4):.4f})")

    # minimum of J from the library solver run to convergence, for C = 0.01 and the chosen C
    C_runs = [0.01, best_C]
    optimum = {}
    for C in C_runs:
        ref = LogisticRegression(C=C, class_weight="balanced", tol=1e-10, max_iter=100000,
                                 random_state=SEED).fit(X_train, y_train)
        W_star, b_star = ref.coef_.T, ref.intercept_       # W: one column per class
        J_star = loss(W_star, b_star, X_train, y_train, C)
        gW, gb = gradient(W_star, b_star, X_train, y_train, C)
        print(f"C = {C:g}: J* = {J_star:.6f}, largest gradient at the minimum "
              f"{max(np.abs(gW).max(), np.abs(gb).max()):.1e}")
        optimum[C] = (W_star, b_star, J_star)

    # largest curvature L of J at the minimum, for each C
    L, L_history = {}, {}
    for C in C_runs:
        W_star, b_star, _ = optimum[C]
        L[C], L_history[C] = curvature(W_star, b_star, X_train, y_train, C, rng)
        print(f"C = {C:g}: L = {L[C]:.4g}  (||Hv|| after 10, 50, 100 iterations: "
              f"{L_history[C][9]:.4g}, {L_history[C][49]:.4g}, {L_history[C][99]:.4g})")
    report("Largest curvature L at C = 0.01", f"{L[1e-2]:.3g}")
    report("Largest curvature L at best C", f"{L[best_C]:.3g}")

    # condition number: largest over smallest curvature, the smallest being lambda = 1/(C N)
    N = len(y_train)
    kappa = {C: L[C] * C * N for C in C_runs}

    # plain gradient descent: 5000 steps of size 1/L from zero, for each C
    n_steps = 5000
    gap = {}
    for C in C_runs:
        gap[C] = gradient_descent(X_train, y_train, C, 1 / L[C], n_steps, optimum[C][2])
        print(f"C = {C:g}: kappa = {kappa[C]:.4g}; J - J* after 1000, 2000, 3000, 4000, 5000 steps: "
              + ", ".join(f"{gap[C][k - 1]:.3g}" for k in range(1000, n_steps + 1, 1000)))
    report("Condition number kappa at C = 0.01", f"{kappa[1e-2]:.3g}")
    report("Condition number kappa at best C", f"{kappa[best_C]:.3g}")
    report("J - J* after 5000 steps, eta = 1/L, C = 0.01", f"{gap[1e-2][-1]:.3g}")
    report("J - J* after 5000 steps, eta = 1/L, best C", f"{gap[best_C][-1]:.3g}")

    # above the limit: 5000 steps of size 2.5/L at the chosen C (1)
    gap_big = gradient_descent(X_train, y_train, best_C, 2.5 / L[best_C], n_steps, optimum[best_C][2])
    marks = [1, 2, 3, 10, 100, 1000, 2000, 3000, 4000, 5000]
    print(f"C = {best_C:g}, eta = 2.5/L: J - J* after steps {marks}: "
          + ", ".join(f"{gap_big[k - 1]:.3g}" for k in marks))
    report("J - J* after 5000 steps, eta = 2.5/L, best C", f"{gap_big[-1]:.3g}")

    # Nesterov's momentum: 5000 steps with eta = 1/L at the chosen C
    momentum = (np.sqrt(kappa[best_C]) - 1) / (np.sqrt(kappa[best_C]) + 1)
    gap_nesterov = nesterov(X_train, y_train, best_C, 1 / L[best_C], momentum, n_steps,
                            optimum[best_C][2])
    print(f"C = {best_C:g}, Nesterov (momentum {momentum:.4f}): J - J* after 1000, 2000, 3000, 4000, 5000 steps: "
          + ", ".join(f"{gap_nesterov[k - 1]:.3g}" for k in range(1000, n_steps + 1, 1000)))
    if np.any(gap_nesterov <= 0):
        print(f"  J - J* first drops to 0 or below at step {np.argmax(gap_nesterov <= 0) + 1}")
    print(f"  plain gradient descent at the same C after {n_steps} steps: {gap[best_C][-1]:.3g}")
    report("J - J* after 5000 steps, Nesterov, best C", f"{gap_nesterov[-1]:.3g}")

    # figure 2.3a: J - J* at the chosen C; (a) all steps for the three runs,
    # (b) the last 50 steps for the two learning rates
    steps = np.arange(1, n_steps + 1)
    runs = {"$\\eta$ = 1/L": gap[best_C], "$\\eta$ = 2.5/L": gap_big}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, values in runs.items():
        axes[0].plot(steps, values, label=name)
        axes[1].plot(steps[-50:], values[-50:], ".-", label=name)
    # Nesterov: only the steps where J - J* > 0
    positive = gap_nesterov > 0
    axes[0].plot(steps[positive], gap_nesterov[positive],
                 label=f"Nesterov, $\\eta$ = 1/L, $\\theta$ = {momentum:.4f}")
    axes[0].set_yscale("log")
    axes[0].set_title(f"(a) All {n_steps} steps (C = {best_C:g})")
    axes[1].set_title("(b) The last 50 steps")
    for ax in axes:
        ax.set_xlabel("step")
        ax.set_ylabel("$J - J^\\star$")
        ax.legend()
    fig.tight_layout()
    save_figure(fig, "2.3a")

    # ------------- 2.4 Test predictions -------------

    # predict every test object with the model of 2.1 at the chosen C
    is_test = split == split_names.index("test")
    test_pred = models[best_C].predict(X[is_test])
    predictions = pd.DataFrame({"object_id": data["object_id"][is_test],
                                "predicted_class": class_names[test_pred]})
    predictions.to_csv(OUT_DIR / "test_predictions_linear.csv", index=False)

    # sanity check: the predicted classes should be roughly as balanced as in train
    print(f"\nTest predictions ({len(predictions)} objects):")
    print(predictions["predicted_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
