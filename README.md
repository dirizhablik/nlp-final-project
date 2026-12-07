# Intended Sarcasm Detection on iSarcasmEval

NLP final project. We compare three approaches of increasing sophistication on
**SemEval-2022 Task 6 (iSarcasmEval), Subtask A, English**: binary intended-sarcasm
detection (1 = sarcastic, 0 = not). The question is whether stronger models pick up subtle
sarcasm or mostly learn surface cues.

The three approaches:

1. A rule-based cue model (VADER sentiment contrast, intensifiers, punctuation, emoji, …)
2. TF-IDF + Logistic Regression
3. Fine-tuned `roberta-base`

On top of these, we run a computational efficiency analysis, a rephrasing experiment, a comparison
with human annotators, and error analysis.

**Primary metric:** F1 on the sarcastic class (`f1_score(..., average="binary", pos_label=1)`),
as defined by the shared task. We also report precision, recall, accuracy and the confusion matrix.

> **Status:** complete. All models (incl. rephrase-augmented variants and 3 RoBERTa seeds),
> experiments, significance tests, error analysis and figures are in `results/`; the report is
> `report/final_report.md`. RoBERTa was trained on a Colab GPU (`notebooks/02_roberta_colab.ipynb`).

## Setup

Requires **Python 3.12 or newer** (the pinned NumPy 2.5 doesn't support 3.11 or older).
3.12 is recommended because it's what Google Colab runs.

```bash
git clone https://github.com/dirizhablik/nlp-final-project.git && cd nlp-final-project
make setup          # creates .venv with python3.12 and installs requirements-dev.txt
source .venv/bin/activate
```

If your interpreter has a different name, pass it in: `make setup PYTHON=python3.13`.

Without `make`:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

On **Google Colab**, use `notebooks/02_roberta_colab.ipynb`. It clones the repo, installs everything
except `torch` (Colab already provides it), trains and evaluates RoBERTa, reruns the experiments and
analysis, and downloads `results.zip` for you to copy into `results/` and commit. Fine-tuning RoBERTa
needs a GPU in practice: on an 8 GB Mac with MPS it swaps and an epoch takes far too long.

**If the repo lives in an iCloud-synced folder** (e.g. Desktop or Documents with iCloud Drive on),
macOS can evict files from `.venv/` and `checkpoints/` to the cloud, and Python then hangs while
importing them. Keep those two out of iCloud with a `.nosync` folder and a symlink (both names are
gitignored):

```bash
python3.12 -m venv .venv.nosync && ln -s .venv.nosync .venv
mkdir checkpoints.nosync && ln -s checkpoints.nosync checkpoints
```

If Hugging Face downloads stall at 0% CPU, set `HF_HUB_DISABLE_XET=1` for the first download of
`roberta-base`.

## Data

The raw files are committed in `data/raw/`. They come from
[iabufarha/iSarcasmEval](https://github.com/iabufarha/iSarcasmEval) at commit `dfc708b`. They're
redistributed under the dataset's MIT license (see `data/raw/LICENSE`) and were renamed as follows:

| `data/raw/` file | Source | Contents |
|---|---|---|
| `train.En.csv` | `train/train.En.csv` | 3,468 tweets (867 sarcastic) with author rephrasings and category labels |
| `task_A_En_test.csv` | `test/task_A_En_test.csv` | 1,400 test tweets (200 sarcastic) |
| `task_C_En_test.csv` | `test/task_C_En_test.csv` | 200 test (sarcastic, rephrase) pairs |
| `human_task_A_En.csv` | `third-party annotations/english_task_a.csv` | 5-annotator human labels for the Task A test set |
| `human_task_C_En.csv` | `third-party annotations/english_task_c.csv` | Human labels for the Task C test pairs |

Processed splits (`data/processed/`) are committed too, so all three of us use the exact same
split. Model checkpoints are gitignored and must **not** be committed because they're too large.

### Exploratory analysis

`notebooks/01_eda.ipynb` explores the raw data and motivates every cleaning decision. Its
last section is a summary table of findings and decisions. The notebook is committed with
its outputs, so you can read it on GitHub without running it. To re-run it:

```bash
jupyter lab notebooks/01_eda.ipynb      # or: jupyter nbconvert --execute --inplace --to notebook notebooks/01_eda.ipynb
```

The notebook only reads `data/raw/`. The decisions themselves are implemented in `src/data.py`.

### Processed splits

`python -m src.data` builds `data/processed/{train,val,test}.csv` (columns `id, text, label,
rephrase`) and `stats.json`. The result is deterministic, so re-running it produces identical
files. In order, it:

1. drops the one empty tweet;
2. unescapes HTML entities and replaces URLs with `<URL>` and @mentions with `<USER>`, without
   changing case, punctuation or emoji (the options live in `configs/base.yaml` under `cleaning`);
3. drops all 12 rows of the 5 duplicate texts with conflicting labels, and keeps one copy of
   each other duplicate. One pair becomes identical only after URL masking, so 5 copies are
   dropped rather than the 4 the EDA counted;
4. splits train 85/15 into train/val, stratified by label (seed 42), keeping identical texts on
   the same side;
5. checks for leakage, and fails if a val/test text or val rephrasing appears in training data.

| Split | Rows | Sarcastic |
|---|---|---|
| train | 2,932 | 733 (25.0%) |
| val | 518 | 129 (24.9%) |
| test | 1,400 | 200 (14.3%) |

The test set is cleaned the same way, but no rows are removed. `stats.json` records the cleaning
counts, length statistics and a hash of each split's ids, so you can quickly confirm everyone
has the same split.

## Repository layout

| Path | What it is |
|---|---|
| `src/models/base.py` | `SarcasmModel` abstract base class: the interface every model implements |
| `src/models/baseline.py` + `configs/{majority,always_sarcastic}.yaml` | Reference baselines: majority class (always non-sarcastic) and always sarcastic |
| `src/models/__init__.py` | Model registry (`majority`, `always_sarcastic`, `rule`, `tfidf`, `roberta`, `tfidf_aug`, `roberta_aug`), lazily imported |
| `src/models/rule_based.py` + `configs/rule.yaml` | Rule-based cue model |
| `src/models/tfidf_lr.py` + `configs/tfidf.yaml` | TF-IDF + Logistic Regression |
| `src/models/roberta.py` + `configs/roberta.yaml` | Fine-tuned roberta-base |
| `configs/{tfidf,roberta}_aug.yaml` | `tfidf_aug` / `roberta_aug`: the same models, also trained on each train tweet's author rephrase as an extra non-sarcastic example (`src.data.with_rephrases`) |
| `src/data.py` | Load, clean, split, stats, leakage checks |
| `src/evaluate.py` | Metrics, timing, results/predictions writer |
| `src/run.py` | Entry point: `python -m src.run --model ... --split ...` |
| `src/utils.py` | Config loading, seeding, logging, device selection |
| `src/experiments/rephrase.py` | Rephrasing experiment: sarcastic tweet vs. the author's non-sarcastic rephrase |
| `src/experiments/human_comparison.py` | Model errors vs. the 5 third-party annotators per test tweet |
| `src/analysis/results_table.py` | One Markdown/LaTeX table of metrics + efficiency for the report |
| `src/analysis/plots.py` | Report figures, written to `results/figures/` |
| `src/analysis/significance.py` | Paired bootstrap tests between models, and mean/SD over RoBERTa seeds |
| `src/analysis/error_analysis.py` | Error overlap, cue/length/difficulty breakdowns and examples, written to `results/error_analysis.md` |
| `configs/base.yaml` | Seed, paths, split size |
| `notebooks/` | `01_eda.ipynb`: exploratory data analysis (read-only on `data/raw/`); `02_roberta_colab.ipynb`: RoBERTa + everything downstream on a Colab GPU |
| `report/final_report.md` | Draft final report (numbers from `results/`) |
| `tests/` | pytest suite |
| `data/raw/`, `data/processed/` | Dataset and our fixed split (committed) |
| `results/` | Metrics JSON + prediction CSVs per model/split, experiment JSONs, `figures/`, `error_analysis.md` (committed) |
| `checkpoints/` | Saved models, local only (gitignored) |

### How the pieces fit

Every model subclasses `SarcasmModel` and implements three methods:

| Method | Contract |
|---|---|
| `fit(train, val)` | Train on `train`; use `val` only for tuning (threshold, grid search, epoch) |
| `predict_scores(texts)` | One score per text, **higher = more sarcastic** |
| `size()` | e.g. `{"n_parameters": ...}` or `{"n_features": ...}` for the efficiency comparison |

The base class provides the rest:

| Method | What it does |
|---|---|
| `predict(texts)` | Thresholds the scores at `self.threshold` |
| `report()` | Extra details stored with the results (override to add best params, top features, …) |
| `save(dir)` / `load(dir)` | Write/read `state.json`: config, seed, threshold and every attribute listed in the class's `state_attrs`. Models with weights extend both (see `TfidfLRModel`) |

`src/run.py` works with any registered model:

- `--split val`: builds a fresh model, fits it, saves it to `checkpoints/<model>/`, then evaluates
  it on val.
- `--split test`: loads that saved model and evaluates it on test. It never refits, so the test
  set can't influence tuning.

To add a model: subclass `SarcasmModel`, add one line to the registry, and add `configs/<name>.yaml`.
`tests/test_models_base.py` checks that every registered model follows the contract.

## Reproducing results

```bash
python -m src.data                                # build data/processed/ splits + stats
for m in majority always_sarcastic rule tfidf tfidf_aug roberta roberta_aug; do
  python -m src.run --model $m --split val        # fit, tune on val, save to checkpoints/
  python -m src.run --model $m --split test       # load the saved model, evaluate once on test
done
for m in roberta roberta_aug; do for seed in 1 2; do   # extra seeds -> results/<model>_seed<N>/
  python -m src.run --model $m --split val --seed $seed
  python -m src.run --model $m --split test --seed $seed
done; done
python -m src.experiments.rephrase                # -> results/rephrase.json, results/rephrase/
python -m src.experiments.human_comparison        # -> results/human_comparison.json
python -m src.analysis.error_analysis             # -> results/error_analysis.{md,json}
python -m src.analysis.significance               # -> results/significance.json (paired tests, seeds)
python -m src.analysis.plots                      # -> results/figures/*.png
python -m src.analysis.results_table              # print the table (--format latex for the report)
```

RoBERTa needs a GPU in practice; `notebooks/02_roberta_colab.ipynb` runs this whole block on Colab.
The experiments and analysis skip any model that has no checkpoint or predictions yet.

Each run writes two files to `results/<model>/`:
- `<split>.json` holds the metrics (F1 with a bootstrap 95% CI, precision and recall for the
  sarcastic class, accuracy, macro-F1, ROC-AUC, PR-AUC, the confusion matrix as
  `[[TN, FP], [FN, TP]]`), timings and model size.
- `<split>_predictions.csv` holds one row per text: `id, text, label, pred, score`.

Test-set results (official test, 1,400 tweets, 14.3% sarcastic):

| Model | val F1 (sarc.) | test F1 (sarc.) | test F1 95% CI | test precision | test recall | test accuracy | test ROC-AUC |
|---|---|---|---|---|---|---|---|
| Majority class (always non-sarcastic) | 0.000 | 0.000 | – | 0.000 | 0.000 | 0.857 | 0.500 |
| Always sarcastic | 0.399 | 0.250 | [0.222, 0.278] | 0.143 | 1.000 | 0.143 | 0.500 |
| Rule-based cues (weights + threshold tuned on val) | 0.370 | 0.300 | [0.262, 0.338] | 0.191 | 0.695 | 0.537 | 0.654 |
| TF-IDF + LR (C=1, balanced, threshold 0.5) | 0.360 | 0.285 | [0.239, 0.329] | 0.211 | 0.440 | 0.685 | 0.620 |
| TF-IDF + LR + rephrases (`tfidf_aug`) | 0.362 | 0.259 | [0.211, 0.305] | 0.207 | 0.345 | 0.718 | 0.607 |
| RoBERTa-base (seed 42; balanced loss, epoch 4) | 0.466 | 0.366 | [0.312, 0.421] | 0.293 | 0.490 | 0.758 | 0.686 |
| RoBERTa-base + rephrases (`roberta_aug`, seed 42) | 0.433 | 0.363 | [0.314, 0.410] | 0.276 | 0.530 | 0.734 | 0.677 |
| Human majority vote (5 annotators) | – | 0.613 | [0.562, 0.656] | 0.495 | 0.805 | 0.855 | 0.906 |

Each `results/<model>/<split>.json` also has PR-AUC and its chance level (the share of
sarcastic texts). The F1 CI is a 1,000-resample bootstrap over test texts, seeded from
`configs/base.yaml`. `results/significance.json` has paired bootstrap tests between models:
RoBERTa beats the rule-based model by +0.066 F1 (95% CI [+0.018, +0.121]) and TF-IDF by +0.081
([+0.033, +0.132]); rule-based vs TF-IDF is not significant (+0.015, [−0.033, +0.060]). Over three
seeds (42, 1, 2), RoBERTa's test F1 is 0.378 ± 0.038 and `roberta_aug`'s 0.342 ± 0.063.

Sarcastic F1 depends on how common sarcasm is in a split. The always-sarcastic baseline gets
2p / (1 + p) for a sarcastic share p: 0.25 on test, 0.40 on val, 0.67 on a 50/50 set. So compare
models on the same split, never val against test. ROC-AUC does not depend on the class mix (0.5
is chance), so it is the fairer number for comparing ranking quality across splits.

We keep the splits as they are. Train and val are stratified at the training file's 25%. The
official test set is not resampled: that keeps it comparable with the shared task and with human
performance. The difference in class mix still matters for tuning. On val, flagging almost
everything already gives F1 0.40, so a threshold tuned for val F1 flags too much on test. Tuning
TF-IDF's threshold on val (it picked 0.40) raised val F1 to 0.443 but lowered test F1 to 0.272.
So TF-IDF keeps a fixed 0.5 threshold, and `class_weight="balanced"` handles the imbalance (see
`configs/tfidf.yaml` to rerun that ablation).

### Robustness experiments

**Rephrasing** (`results/rephrase.json`). Each sarcastic tweet is paired with its author's
non-sarcastic rephrase of the same meaning: 129 pairs from val, 200 Task C pairs from test.
*Pairwise accuracy* is the share of pairs where the tweet scores higher than its rephrase
(0.5 = chance; ties count half). It needs no threshold.

| Model | val pairwise acc. | test pairwise acc. | test: tweet flagged | test: rephrase flagged |
|---|---|---|---|---|
| Rule-based | 0.593 | 0.630 | 0.640 | 0.500 |
| TF-IDF + LR | 0.504 | 0.557 | 0.435 | 0.375 |
| TF-IDF + LR + rephrases | 0.721 | 0.662 | 0.330 | 0.145 |
| RoBERTa-base (seed 42) | 0.659 | 0.685 | 0.455 | 0.155 |
| RoBERTa-base + rephrases (seed 42) | 0.930 | 0.860 | 0.445 | 0.055 |
| Humans (Task C majority) | – | 0.970 | – | – |

TF-IDF is near chance at telling a tweet from its rephrase, which fits a model that keys on topic
words shared by both texts; RoBERTa separates the pairs best of the three main models. Training on
the train rephrases (`*_aug`) raises pairwise accuracy a lot but not test F1 (see the report,
Section 5.6).

**Human difficulty** (`results/human_comparison.json`). Of the 200 sarcastic test tweets, 161 were
recognized by at least 3 of 5 annotators ("easy") and 39 were not ("hard").

| Model | recall, easy | recall, hard | false-positive rate (sincere, clear to humans) | Cohen's κ with human majority |
|---|---|---|---|---|
| Rule-based | 0.745 | 0.487 | 0.486 | 0.099 |
| TF-IDF + LR | 0.497 | 0.205 | 0.262 | 0.150 |
| RoBERTa-base | 0.565 | 0.179 | 0.162 | 0.326 |

On human-hard sarcasm every model flags tweets at about its false-positive rate, i.e. none detects
it. RoBERTa's advantage is on human-easy sarcasm, and it agrees most with the annotators. `results/error_analysis.md` has the error overlap, per-cue precision,
length breakdown and examples; `results/figures/` has the plots.

The final report is `report/final_report.md`.

### Experimental protocol

- All tuning (thresholds, hyperparameters, epoch selection) uses the fixed validation split only.
- The test set is evaluated **once per final config**, and nothing is tuned on it.
- All randomness is seeded from `seed` in `configs/base.yaml`.

## Development workflow

- Make one branch per piece of work, e.g. `feature/rule-based`, `feature/tfidf`,
  `feature/evaluate`. Open a PR into `main` and get a teammate to review it.
  Don't push directly to `main`.
- Keep each branch to the files for that piece of work. Changes to common files, especially
  the `SarcasmModel` interface or the data schema, go in their own small PR so everyone can
  rebase onto them quickly.
- Pull `main` often: `git switch main && git pull && git switch - && git rebase main`.
- Before pushing, run `make lint test`. Use `make format` to auto-fix style.
- Hyperparameters go in `configs/*.yaml`, not in code.
- Use `logging` rather than `print`.

## References

- Abu Farha et al. (2022). *SemEval-2022 Task 6: iSarcasmEval, Intended Sarcasm Detection in
  English and Arabic.* SemEval-2022. https://aclanthology.org/2022.semeval-1.111
- Abu Farha et al. (2022). *Sarcasm Detection is Way Too Easy! An Empirical Comparison of Human
  and Machine Sarcasm Detection.* Findings of EMNLP 2022.
