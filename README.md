# Classifying space objects from their orbits

Every object in low Earth orbit slowly falls because of the atmosphere. How fast it
falls, and whether it ever climbs back up, says a lot about what it is. In this project
I classify objects into four classes (**active payload, dead payload, rocket body,
fragment**) from 128 days of their orbital elements, look for objects whose label is
probably wrong, and find satellite breakups in a catalogue of fragments.

Python, NumPy, scikit-learn, matplotlib. Gradient descent and Nesterov momentum are
written by hand in NumPy.

The project started as my coursework for the Machine Learning module of the MPhil in
Data Intensive Science at the University of Cambridge (2026).

![Features of the labelled objects](figures/1.2c.png)

## Data

- `data/learning_set.npz`: 3,463 objects. Each has three daily series of 128 values:
  semi-major axis $a$, eccentricity $e$ and drag term $\beta$. The split is
  2,077 training, 691 validation and 695 test objects (test labels are hidden).
- `data/catalogue.csv`: orbital elements of many objects over one year, with the
  object type (used to find breakups among the fragments).

## What each script does

| Script | What it does | Run time |
|---|---|---|
| `step1.py` | Data checks, four hand-made features (mean altitude, decay rate, number of re-boosts, mean drag), rules that flag objects with a suspicious label | ~20 s |
| `step2.py` | Logistic regression on the raw series; what its weights learn; my own gradient descent, curvature by power iteration, Nesterov momentum | ~1.5 min |
| `step3.py` | Neural network (MLP) with and without weight decay, training on noisy labels, list of suspect labels | ~6 min |
| `step4.py` | PCA, t-SNE, k-means and Gaussian mixtures; breakups found from the inclination of fragments | ~1 min |

`common.py` holds the functions the scripts share. Each script prints its main results
(lines starting with `>>`), saves its figures to `figures/` and its files to `outputs/`.
The figure names follow the sections in the scripts and in the report (e.g. `2.3a.png`
is from section 2.3 of `step2.py`).

## Main results

Validation balanced accuracy (four classes, so a random guess gives 0.25):

| Model | Balanced accuracy |
|---|---|
| Majority class | 0.250 |
| Logistic regression, C = 1 | 0.836 |
| MLP, no weight decay (mean of last 500 epochs) | 0.841 |
| MLP, weight decay α = 1 (mean of last 500 epochs) | 0.859 |

What I found along the way:

- **About 10 % of the labels look wrong.** Simple physical rules (an active payload
  never re-boosts, a fragment has low drag, ...) flag 275 of 2,768 labelled objects.
- **Weight decay stops the network from learning the wrong labels.** With weight decay
  the training accuracy stays at 0.909, close to 1 − 0.099. Without it the network
  reaches 0.980, so it memorises the wrong labels, and its validation loss keeps rising.
  From the mistakes of the network I list 201 objects whose label I think is wrong
  (`outputs/suspect_labels.csv`).
- **The linear model finds the decay rate by itself.** Its weights on $a(t)$ are almost
  straight lines in time, so the weighted sum is the slope of $a(t)$
  (correlation −0.982 with the decay rate).
- **Plain gradient descent is too slow here, momentum fixes it.** At C = 1 the condition
  number is about 56,000. After 5,000 steps plain gradient descent is still 0.09 above
  the minimum, while Nesterov momentum reaches it at step 2,963.
- **One principal component describes $a(t)$.** It explains 98.4 % of the variance and
  is the decay rate (correlation 1.00).
- **Two breakups.** The inclination of a fragment barely changes over the year, so the
  fragments of one breakup share it. A Gaussian mixture on the inclinations finds two
  breakups, with 62 and 60 fragments.

| Learning curves of the network | Gradient descent vs Nesterov |
|---|---|
| ![](figures/3.1.png) | ![](figures/2.3a.png) |

| t-SNE: PCA inputs vs hand-made features | Breakups in the inclination of fragments |
|---|---|
| ![](figures/4.2.png) | ![](figures/4.4c.png) |

The full write-up with all figures is in [`report/report.pdf`](report/report.pdf).

## How to run

Tested with Python 3.14.7. From the top folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt

python step1.py
python step2.py
python step3.py
python step4.py
```

Every script uses `SEED = 0`, so the results are the same on every run.

## Project layout

```
├── common.py          shared functions (features, inputs, plotting)
├── step1.py ... step4.py
├── data/              learning set and catalogue
├── figures/           figures written by the scripts
├── outputs/           test predictions, suspect labels, breakups
└── report/            report (LaTeX source and PDF)
```

## Author

Yelizaveta. Code under the MIT licence, see [`LICENSE`](LICENSE).
