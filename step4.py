"""Step 4: unsupervised learning (PCA, t-SNE, clustering) and breakups in the catalogue.

Run time: about 1 minute.
Run from the top folder of the project:  python step4.py
"""
SEED = 0  # used for every random number generator in this script

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, norm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

from common import (ensure_dirs, load_learning_set, report, set_plot_style, save_figure,
                    compute_features, build_inputs, load_catalogue, OUT_DIR, CLASS_COLORS, FEATURE_NAMES)

rng = np.random.default_rng(SEED)


def plot_class_table(ax, table):
    """Draw a label x cluster table as a heat map: colour is the fraction of the class in each
    cluster (rows sum to 1), the number is the count; clusters are ordered by the class they hold most."""
    order = sorted(table.columns, key=lambda c: list(table.index).index(table[c].idxmax()))
    table = table[order]
    frac = table.div(table.sum(axis=1), axis=0)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, table.iat[i, j], ha="center", va="center", fontsize=8,
                    color="white" if frac.iat[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel("cluster")
    ax.grid(False)


def main():
    """Step 4: print the key results, save the figures and the breakups file."""
    ensure_dirs()
    set_plot_style()
    
    data = load_learning_set()

    # ------------- 4.1 PCA of the semi-major axis a(t) -------------

    # a(t) of every object, centred on its own mean, so only the shape of the series remains
    a = data["series"][:, 0, :].astype(np.float64)
    a_centred = a - a.mean(axis=1, keepdims=True)

    pca_a = PCA(random_state=SEED)
    scores_a = pca_a.fit_transform(a_centred)
    print("Explained variance ratio of the first 5 components:",
          np.round(pca_a.explained_variance_ratio_[:5], 3))
    report("PC1 share of the variance of a(t)", f"{pca_a.explained_variance_ratio_[0]:.3g}")

    # correlation of the PC1 score with each feature of step 1, over all objects
    features = compute_features(data["series"], data["day"])
    r = [np.corrcoef(scores_a[:, 0], features[:, j])[0, 1] for j in range(len(FEATURE_NAMES))]
    print("\nCorrelation of the PC1 score with the features of step 1 (Pearson, Spearman):")
    for j, name in enumerate(FEATURE_NAMES):
        print(f"  {name:20s} {r[j]:+.3f}  {spearmanr(scores_a[:, 0], features[:, j]).statistic:+.3f}") # type: ignore
    best = int(np.argmax(np.abs(r)))
    report("Feature most correlated with PC1", FEATURE_NAMES[best].split(" [")[0])  
    report("Correlation of PC1 with that feature", f"{r[best]:#.3g}")  

    # figure 4.1: 
    # (a) the first three components against the day; 
    # (b) the PC1 score against the feature it correlates with most
    label, class_names = data["label"], data["class_names"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in range(3):
        axes[0].plot(data["day"], pca_a.components_[k], lw=2 if k == 0 else 1,
                     label=f"PC{k + 1} ({pca_a.explained_variance_ratio_[k]:.3f} of the variance)")
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_xlabel("day")
    axes[0].set_ylabel("component value")
    axes[0].set_title("(a) Principal components of the centred a(t)")
    axes[0].legend(fontsize=9)

    test = label < 0
    axes[1].scatter(features[test, best], scores_a[test, 0], s=5, color="lightgrey", label="test (no label)")
    for k, cls in enumerate(class_names):
        axes[1].scatter(features[label == k, best], scores_a[label == k, 0], s=5,
                        color=CLASS_COLORS[cls], label=cls)
    axes[1].set_xlabel(FEATURE_NAMES[best])
    axes[1].set_ylabel("PC1 score [km]")
    axes[1].set_title(f"(b) PC1 score against {FEATURE_NAMES[best].split(' [')[0]} (r = {r[best]:.3f})")
    axes[1].legend(fontsize=9, markerscale=3)
    fig.tight_layout()
    save_figure(fig, "4.1")

    # ------------- 4.2 t-SNE embeddings -------------

    # input 1: the first 10 principal components of the standardised inputs of step 1.4
    is_train = data["split"] == list(data["split_names"]).index("train")
    X = build_inputs(data["series"], is_train)
    pca_X = PCA(n_components=10, random_state=SEED)
    pcs = pca_X.fit_transform(X)
    print(f"\n10 principal components of the inputs keep {pca_X.explained_variance_ratio_.sum():.3f} of the variance")

    # input 2: the four features of step 1, each standardised (they have different units)
    features_std = (features - features.mean(axis=0)) / features.std(axis=0)
    inputs = {"principal components": pcs, "features": features_std}

    # t-SNE of each input 
    embeddings = {name: TSNE(random_state=SEED).fit_transform(Z) for name, Z in inputs.items()}

    # figure 4.2: the two embeddings, one point per object, coloured by the label in the file
    titles = {"principal components": "(a) From the first 10 principal components of the inputs",
              "features": "(b) From the four standardised features of step 1"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (name, E) in zip(axes, embeddings.items()):
        ax.scatter(E[test, 0], E[test, 1], s=3, color="lightgrey", label="test (no label)")
        for k, cls in enumerate(class_names):
            ax.scatter(E[label == k, 0], E[label == k, 1], s=3, color=CLASS_COLORS[cls], label=cls)
        ax.set_title(titles[name])
        ax.set_xticks([])   
        ax.set_yticks([])
    axes[0].legend(markerscale=4, fontsize=9)
    fig.suptitle("t-SNE embeddings of the learning set", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "4.2")

    # fraction of the 10 nearest neighbours that share the label
    labelled = label >= 0
    y = label[labelled]
    print("\nMean fraction of the 10 nearest neighbours with the same label:")
    for name, Z in inputs.items():
        nn = NearestNeighbors(n_neighbors=10).fit(Z[labelled])
        _, idx = nn.kneighbors()  
        same = (y[idx] == y[:, None]).mean(axis=1)
        per_class = ", ".join(f"{cls} {same[y == k].mean():.3f}" for k, cls in enumerate(class_names))
        print(f"  {name:20s} {same.mean():.3f}  (per class: {per_class})")
        report(f"Same-label fraction of 10 nearest neighbours, {name}", f"{same.mean():.3g}")

    # ------------- 4.3 Clustering -------------

    # four clusters from each input, with k-means and with a Gaussian mixture, fitted on all objects
    methods = {"k-means": lambda: KMeans(n_clusters=4, random_state=SEED),
               "Gaussian mixture": lambda: GaussianMixture(n_components=4, random_state=SEED)}
    results = {}
    for name, Z in inputs.items():
        for method, make in methods.items():
            clusters = make().fit_predict(Z)
            ari = adjusted_rand_score(y, clusters[labelled])
            table = pd.crosstab(class_names[y], clusters[labelled], rownames=["label"], colnames=["cluster"])
            print(f"\n{name}, {method}: adjusted Rand index {ari:.3f}")
            print(table.to_string())
            report(f"Adjusted Rand index, {name}, {method}", f"{ari:.3g}")
            results[(name, method)] = (table, ari)
    print("\nAdjusted Rand index (rows: input, columns: method):")
    print(pd.DataFrame({m: {n: results[(n, m)][1] for n in inputs} for m in methods}).round(3).to_string())

    # figure 4.3a: how each class splits over the four clusters, for each input and method
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, ((name, method), (table, ari)) in zip(axes, results.items()):
        plot_class_table(ax, table)
        ax.set_title(f"{name}\n{method}: ARI = {ari:.3f}", fontsize=10)
    fig.suptitle("Labels against the four clusters (colour: fraction of the class, number: objects)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "4.3a")

    # Gaussian mixtures with 2 to 12 components on all objects
    n_range = np.arange(2, 13)
    bic = {name: np.array([GaussianMixture(n_components=n, random_state=SEED).fit(Z).bic(Z)
                           for n in n_range])
           for name, Z in inputs.items()}
    print("\nBIC of Gaussian mixtures with 2 to 12 components:")
    for name, values in bic.items():
        print(f"  {name:20s} " + "  ".join(f"{n}: {b:.0f}" for n, b in zip(n_range, values)))
        report(f"Mixture components with the lowest BIC, {name}", int(n_range[np.argmin(values)]))

    # figure 4.3b: BIC against the number of components
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, values) in zip(axes, bic.items()):
        best_n = n_range[np.argmin(values)]
        ax.plot(n_range, values, "o-")
        ax.axvline(4, color="grey", ls="--", lw=1, label="four classes")
        ax.axvline(best_n, color="black", ls=":", lw=1.2, label=f"lowest BIC ({best_n})")
        ax.set_xticks(n_range)
        ax.set_xlabel("number of components")
        ax.set_ylabel("BIC")
        ax.set_title(titles[name])
        ax.legend(fontsize=9)
    fig.suptitle("BIC of Gaussian mixtures", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "4.3b")

    # figure 4.3c: the t-SNE maps of 4.2 coloured by the components of the Gaussian mixture with the lowest BIC
    tab20 = plt.get_cmap("tab20").colors  # type: ignore
    colors = [tab20[i] for i in [*range(0, 20, 2), *range(1, 20, 2)]]  # the strong colours first
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (name, Z) in zip(axes, inputs.items()):
        best_n = int(n_range[np.argmin(bic[name])])
        clusters = GaussianMixture(n_components=best_n, random_state=SEED).fit_predict(Z)
        E = embeddings[name]
        for c in range(best_n):
            ax.scatter(E[clusters == c, 0], E[clusters == c, 1], s=3, color=colors[c], label=str(c))
        ax.set_title(f"{titles[name]}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(title="component", markerscale=4, fontsize=8, ncol=6,
                  loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("t-SNE embeddings coloured by the components of the Gaussian mixture with the lowest BIC",
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "4.3c")

    # ------------- 4.4 Breakups in the catalogue -------------

    # the fragments of the catalogue: objects labelled DEB (each object has one label)
    cat = load_catalogue()
    deb = cat[cat["object_type"] == "DEB"]
    deb_ids = deb["object_id"].unique()
    print(f"\nCatalogue: {cat['object_id'].nunique()} objects, {len(deb_ids)} labelled DEB")

    # figure 4.4a: the orbital elements of six random fragments over the year to see which element the bulge and the atmosphere leave unchanged
    elements = {"a_km": "a [km]", "e": "e", "i_deg": "i [deg]",
                "raan_deg": r"$\Omega$ [deg]", "argp_deg": r"$\omega$ [deg]", "M_deg": "M [deg]"}
    shown = rng.choice(deb_ids, size=6, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, (col, name) in zip(axes.flat, elements.items()):
        for obj in shown:
            rows = deb[deb["object_id"] == obj].sort_values("epoch_day")
            ax.plot(rows["epoch_day"], rows[col], ".", ms=2, label=str(obj))
        ax.set_title(name)
    for ax in axes[1]:
        ax.set_xlabel("day of the year")
    axes[0, 0].legend(title="object", markerscale=5, fontsize=8)
    fig.suptitle("Orbital elements of six random fragments of the catalogue over the year",
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "4.4a")

    # median inclination of each fragment over the year: one number per object
    i_median = deb.groupby("object_id")["i_deg"].median()
    z_i = i_median.to_numpy().reshape(-1, 1)
    print(f"Median inclination over the year, {len(z_i)} fragments: from {i_median.min():.2f} to {i_median.max():.2f} deg")

    # Gaussian mixtures with 1 to 5 components on the medians, the lowest BIC selects one
    k_range = np.arange(1, 6)
    gmms = [GaussianMixture(n_components=k, random_state=SEED).fit(z_i) for k in k_range]
    bic_i = np.array([g.bic(z_i) for g in gmms])
    print("BIC on the median inclination: " + "  ".join(f"{k}: {b:.1f}" for k, b in zip(k_range, bic_i)))
    gmm_i = gmms[int(np.argmin(bic_i))]
    print(f"Lowest BIC: {gmm_i.n_components} components") # type: ignore

    # figure 4.4b: BIC against the number of components
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_range, bic_i, "o-")
    ax.axvline(gmm_i.n_components, color="black", ls=":", lw=1.2, # type: ignore
               label=f"lowest BIC ({gmm_i.n_components})") # type: ignore
    ax.set_xticks(k_range)
    ax.set_xlabel("number of components")
    ax.set_ylabel("BIC")
    ax.set_title("BIC of Gaussian mixtures on the median inclination of the fragments")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, "4.4b")

    # components of the selected mixture, ordered by mean: what each one holds
    comp = gmm_i.predict(z_i)
    means = gmm_i.means_[:, 0] # type: ignore
    stds = np.sqrt(gmm_i.covariances_[:, 0, 0]) # type: ignore
    order = np.argsort(means)
    print("\nComponents by mean inclination:")
    print(pd.DataFrame({"mean [deg]": means[order], "std [deg]": stds[order], # type: ignore
                        "fragments": [np.sum(comp == c) for c in order],
                        "min [deg]": [i_median[comp == c].min() for c in order],
                        "max [deg]": [i_median[comp == c].max() for c in order]},
                       index=pd.Index(order, name="component")).round(3).to_string())

    # neighbouring components: distance between the means against the sum of their widths
    print("\nNeighbouring components (distance between means, sum of stds) [deg]:")
    for c1, c2 in zip(order[:-1], order[1:]):
        print(f"  {c1} and {c2}: {means[c2] - means[c1]:.3f} , {stds[c1] + stds[c2]:.3f}") # type: ignore

    # merge neighbouring components whose means are closer than the sum of their stds;
    # a group of one or two objects is a wrong label, not a breakup
    groups = [[order[0]]]
    for c1, c2 in zip(order[:-1], order[1:]):
        if means[c2] - means[c1] < stds[c1] + stds[c2]:  # type: ignore
            groups[-1].append(c2)
        else:
            groups.append([c2])
    breakup = np.full(len(z_i), -1)  # breakup number of each fragment, -1 if left out
    sizes = []
    for g in groups:
        members = np.isin(comp, g)
        if members.sum() <= 2:
            for obj, inc in i_median[members].items():
                print(f"Left out as a wrong label: object {obj}, median i = {inc:.3f} deg")
        else:
            breakup[members] = len(sizes) + 1  # breakups numbered from 1, as in the report
            sizes.append(int(members.sum()))
    print(f"{len(groups)} groups after merging, {len(sizes)} breakups")
    report("Breakups found", len(sizes))
    report("Fragments in each breakup", ", ".join(str(s) for s in sizes))

    # which fragments belong to each breakup
    pd.DataFrame({"object_id": i_median.index, "median_i_deg": i_median.to_numpy().round(3),
                  "breakup": breakup}).to_csv(OUT_DIR / "breakups.csv", index=False)

    # figure 4.4c: histogram of the medians coloured by component, with the Gaussian of each breakup on top; the objects left out are grey
    # (a) the whole range; (b, c) each breakup zoomed in, with the Gaussian of its component
    colors_c = plt.get_cmap("tab10").colors  # type: ignore
    kept = [c for c in order if breakup[comp == c][0] >= 0]
    fig, axes = plt.subplots(1, 1 + len(kept), figsize=(15, 4.5),
                             gridspec_kw={"width_ratios": [2] + [1] * len(kept)})

    width = 0.1  # bin width of panel (a) [deg]
    bins = np.arange(np.floor(i_median.min()), np.ceil(i_median.max()) + width, width)
    for k, c in enumerate(order):
        members = comp == c
        n = int(members.sum())
        if c in kept:
            color, label = colors_c[k], f"component {c}: breakup {breakup[members][0]} ({n} fragments)"
        else:
            color, label = "grey", f"component {c}: left out, wrong label ({n} object{'s' if n > 1 else ''})"
        axes[0].hist(i_median[members], bins=bins, color=color, label=label)  # type: ignore
    axes[0].set_xlabel("median inclination over the year [deg]")
    axes[0].set_ylabel(f"fragments per {width} deg")
    axes[0].set_title("(a) All fragments, coloured by component")
    axes[0].legend(fontsize=8)

    for j, (ax, c) in enumerate(zip(axes[1:], kept)):
        k = list(order).index(c)
        members = comp == c
        # 40 bins over 5 std on each side of the mean (wider if a member lies outside)
        lo = min(means[c] - 5 * stds[c], i_median[members].min()) # type: ignore
        hi = max(means[c] + 5 * stds[c], i_median[members].max()) # type: ignore
        bins_c = np.linspace(lo, hi, 41)
        w = bins_c[1] - bins_c[0]
        ax.hist(i_median[members], bins=bins_c, color=colors_c[k])  # type: ignore
        # Gaussian of the component scaled to the counts per bin
        x = np.linspace(lo, hi, 400)
        ax.plot(x, len(z_i) * w * gmm_i.weights_[c] * norm.pdf(x, means[c], stds[c]),  # type: ignore
                color="black", lw=1, label="Gaussian component")
        ax.set_xlabel("median inclination over the year [deg]")
        ax.set_ylabel(f"fragments per {w:.3f} deg")
        ax.set_title(f"({'bcdefg'[j]}) Breakup {j + 1}: mean {means[c]:.2f} deg, std {stds[c]:.3f} deg") # type: ignore
        ax.legend(fontsize=8)
    fig.suptitle(f"Median inclination of the fragments and the Gaussian mixture with the lowest BIC "
                 f"({gmm_i.n_components} components)", fontweight="bold")  # type: ignore
    fig.tight_layout()
    save_figure(fig, "4.4c")


if __name__ == "__main__":
    main()
