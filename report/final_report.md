# Surface Cues or Understanding? Comparing Rule-Based, Statistical and Transformer Models on Intended Sarcasm

Alex Saidov, Gokul Ramanan, Shruthi Munusamy

> Every number in this report comes from `results/` and can be regenerated with the commands in
> the README (RoBERTa via `notebooks/02_roberta_colab.ipynb`). Tables: `python -m
> src.analysis.results_table --format latex`, `python -m src.analysis.significance`. Figures:
> `results/figures/`.

## Abstract

Sarcasm is hard for NLP because what a post literally says often contradicts what it means. We ask
whether more sophisticated models get better at recognizing *subtle* intended sarcasm, or mostly
learn surface cues. On English iSarcasmEval (SemEval-2022 Task 6, Subtask A), whose labels come from
the tweets' own authors, we compare a handcrafted cue detector, TF-IDF with logistic regression, and
fine-tuned RoBERTa-base. Besides sarcastic-class F1, we probe each model with minimal pairs, formed by
a sarcastic tweet and its author's non-sarcastic rephrase, and with third-party annotations that
show which sarcasm humans find hard. RoBERTa is the best model: F1 0.378 ± 0.038 over three seeds,
against 0.300 for the cue detector and 0.285 for TF-IDF (paired bootstrap, p < 0.01). It is also
better at telling a sarcastic tweet from its rephrase (pairwise accuracy 0.70, against 0.56 to
0.63) and agrees more with human annotators. But the gain stops at sarcasm humans find easy. On
tweets that most annotators did not recognize as sarcastic, no model flags sarcasm more often than
it flags sincere tweets. All models remain far below the human majority vote (F1 0.613). Training
on the authors' rephrasings as extra non-sarcastic examples raises minimal-pair accuracy (to 0.79
for RoBERTa) without improving F1. The models learn to tell sarcasm from paraphrase *style*, not to
recognize sarcasm better.

## 1. Introduction

A post like "Love waiting an hour for the bus in the rain" uses positive words to express
frustration. A model that relies on sentiment words, punctuation or other surface cues may do well
on overt sarcasm and still fail on subtler cases, where the meaning depends on context or shared
world knowledge.

We compare three methods from distinct paradigms: a handcrafted rule-based detector, a
statistical classifier (TF-IDF features with logistic regression), and a fine-tuned pretrained
transformer (RoBERTa-base). We evaluate them along four axes:

1. **Predictive performance:** F1 on the sarcastic class (the official Subtask A metric), plus
   precision, recall, accuracy, macro-F1, ROC-AUC, bootstrap confidence intervals and paired
   significance tests.
2. **Computational cost:** training time, inference time and model size.
3. **Interpretability:** how easily a decision can be traced back to features of the input.
4. **Robustness to subtle sarcasm:** author-written non-sarcastic rephrasings and third-party
   human annotations.

A high F1 alone cannot tell us whether a model understands sarcasm or exploits cues that happen to
correlate with it. That is why the robustness axis is central to our question. A model that wins
on F1 may also be impractical if it is expensive to run or hard to explain, so cost and
interpretability complete the picture. As an extension, we test whether training on minimal pairs
(each sarcastic tweet and its rephrase) pushes models away from surface cues.

## 2. Data

We use the English portion of iSarcasmEval [1]. Twitter users were asked to share their own
sarcastic and non-sarcastic tweets, so the labels record *intended* sarcasm. Earlier datasets
inferred labels from hashtags such as #sarcasm or from readers' judgments. Hashtag labels are noisy
and leak an obvious cue into the text.

| Split | Total | Sarcastic | Non-sarcastic | % sarcastic |
|---|---|---|---|---|
| Train | 2,932 | 733 | 2,199 | 25.0% |
| Validation | 518 | 129 | 389 | 24.9% |
| Test (official) | 1,400 | 200 | 1,200 | 14.3% |

We held out a stratified 15% of the official training file as validation for all tuning, and scored
the official test set once per final model. Preprocessing is minimal, to keep the cues the
rule-based model relies on. We drop one empty tweet and 17 duplicates (all copies of 5 texts with
conflicting labels, plus extra copies of repeated tweets), decode HTML entities, replace user
mentions and URLs with `<USER>` and `<URL>`, and keep emoji, capitalization and punctuation.

Two properties shape the evaluation. First, the classes are imbalanced: always predicting
"non-sarcastic" gives 85.7% test accuracy and an F1 of 0. Second, the sarcastic share drops from
25% in training to 14.3% in test, so a decision threshold tuned on validation over-flags on test.
We keep the official test distribution, so results stay comparable with the shared task and with
human performance.

Each sarcastic training tweet also has an author-written **non-sarcastic rephrasing** with the same
meaning. The test set has 200 such pairs (Task C), and **third-party annotations** [2] record, for
every test tweet, how many of five annotators judged it sarcastic.

## 3. Methods

**Baselines.** A majority-class model (always non-sarcastic) and an always-sarcastic model. The
latter's F1 (0.250 on test; in general 2p/(1+p) for a sarcastic share p) is the floor for the
primary metric.

**Rule-based cues.** Each tweet gets binary cues: sentiment contrast (VADER [3] finds both
positive and negative sentiment, or a positive word appears with a negative-situation word or a
negative emoji), sarcastic interjections ("oh great", "yeah right"), intensifiers ("so",
"totally"), exaggeration ("best ever", stretched words such as "sooo"), punctuation ("!!", "?!",
ellipses), all-caps words, scare quotes and sarcasm-associated emoji (🙄, 🙃). The score is the sum
of the weights of the cues that fire. A coordinate search tunes the weights (grid {0, 0.5, 1, 2})
and the threshold on validation F1; nothing is learned from train. Tuning switched off scare
quotes and kept every other cue at weight 1, with a threshold that fires on any single cue.

**TF-IDF + logistic regression.** Word unigrams and bigrams (scikit-learn [4]; lowercased,
sublinear TF, min_df 2) feed an L2-regularized logistic regression. We grid-search
C ∈ {0.01, 0.1, 1, 10, 100} × class weighting {none, balanced} on validation F1 and keep the
decision threshold at 0.5. Tuning the threshold on validation raised validation F1 to 0.443 but
lowered test F1 to 0.272, because of the class shift above. The default tokenizer drops punctuation
and emoji, so TF-IDF cannot see cues such as "!!" or 🙄. The selected model uses C = 1 with
balanced class weights.

**RoBERTa.** We fine-tune `roberta-base` [5] with a binary classification head (Hugging Face
Transformers [6], PyTorch [7]): AdamW, learning rate 2e-5, batch size 16, weight decay 0.01, 10%
linear warmup, gradient clipping at 1.0, up to 4 epochs, sequences truncated at 128 tokens (well
above the longest tweet). We train with both plain and class-weighted ("balanced") cross-entropy,
and keep the single (weighting, epoch) with the best validation F1. The threshold on P(sarcastic)
stays at 0.5. We repeat the whole procedure with three seeds (42, 1, 2). Seed 42 is the run used
for the detailed analyses; the other two measure training variance. Weighted loss won for seeds 42
and 1, plain loss for seed 2, and the last epoch was best in all three. With plain loss, the first
epoch always collapsed to predicting no sarcasm at all (validation F1 0).

**Extension: training on minimal pairs (`*_aug`).** For TF-IDF and RoBERTa we also train a variant
that adds each training tweet's author rephrase as an extra non-sarcastic example (733 rows,
giving 3,665 training rows, 20% sarcastic). Everything else, including tuning, is unchanged. Only
training-split rephrases are used. Validation and test rephrases are never trained on, except the
one-word rephrase "No.", which occurs in both. The selected TF-IDF variant uses C = 0.1 (balanced).

## 4. Evaluation protocol

All tuning (thresholds, hyperparameters, epoch selection) uses the fixed validation split, and the
test set is scored once per final configuration (`src/run.py` never refits on `--split test`).
Confidence intervals are 1,000-resample percentile bootstraps over test tweets. To compare two
models we use a **paired bootstrap**: both models are scored on the same resampled tweets, and we
report the F1 difference with its 95% CI and the share of resamples in which the first model does
not win (a one-sided p-value). Overlapping per-model CIs do not settle this question. Because F1
depends on the class mix, we compare models only within a split, and report ROC-AUC (0.5 = chance,
independent of the mix) as the threshold-free ranking measure.

**Rephrasing probe.** For each (sarcastic tweet, author rephrase) pair we report *pairwise
accuracy*: the share of pairs where the model scores the tweet above its rephrase (ties count
half; 0.5 = chance). This is Subtask C's question, and it needs no threshold. Topic and vocabulary
are largely shared within a pair, so a model that only recognizes sarcasm-prone topics should land
near 0.5. We also report how often each text is flagged at the model's threshold.

**Human-difficulty probe.** A sarcastic test tweet is *easy* when at least 3 of 5 annotators
recognized it (161 tweets) and *hard* otherwise (39). We compare recall on the two groups with each
model's false-positive rate, and report agreement with the human majority (Cohen's κ) and the rank
correlation between model scores and the number of annotators who said "sarcastic".

## 5. Results

### 5.1 Predictive performance

| Model | F1 (sarc.) | F1 95% CI | Precision | Recall | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Majority class | 0.000 | – | 0.000 | 0.000 | 0.857 | 0.462 | 0.500 |
| Always sarcastic | 0.250 | [0.222, 0.278] | 0.143 | 1.000 | 0.143 | 0.125 | 0.500 |
| Rule-based cues | 0.300 | [0.262, 0.338] | 0.191 | 0.695 | 0.537 | 0.477 | 0.654 |
| TF-IDF + LR | 0.285 | [0.239, 0.329] | 0.211 | 0.440 | 0.685 | 0.542 | 0.620 |
| RoBERTa-base (seed 42) | **0.366** | [0.312, 0.421] | **0.293** | 0.490 | **0.758** | **0.608** | **0.686** |
| Human majority (5 annotators) | 0.613 | [0.562, 0.656] | 0.495 | 0.805 | 0.855 | 0.762 | 0.906 |

| RoBERTa-base, 3 seeds | val F1 | test F1 | test ROC-AUC |
|---|---|---|---|
| seed 42 / 1 / 2 | 0.466 / 0.472 / 0.425 | 0.366 / 0.348 / 0.421 | 0.686 / 0.677 / 0.714 |
| mean ± SD | 0.454 ± 0.025 | **0.378 ± 0.038** | 0.692 ± 0.020 |

| Paired bootstrap on test (seed-42 runs) | F1 difference | 95% CI | p (first not better) |
|---|---|---|---|
| RoBERTa − rule-based | +0.066 | [+0.018, +0.121] | 0.004 |
| RoBERTa − TF-IDF | +0.081 | [+0.033, +0.132] | < 0.001 |
| rule-based − TF-IDF | +0.015 | [−0.033, +0.060] | 0.26 |

*Figure 1: `results/figures/metric_comparison.png`. Figure 2: `results/figures/confusion_matrices.png`.*

RoBERTa is the only model clearly better than the others. Its F1 beats both classical models in
the paired test, and every one of its three seeds beats both of them (its lowest seed scores
0.348). It also has the best precision, accuracy, macro-F1 and ROC-AUC. The two classical models
cannot be separated on F1 (p = 0.26). They trade off against each other: the rule-based detector
has higher recall (0.695) because it fires on any single cue, flagging 52% of test tweets; TF-IDF
flags 30% and has higher macro-F1. The rule-based model's validation ROC-AUC (0.535) is close to
chance, so its better test ranking (0.654) may partly reflect cues that happen to suit the test
tweets. All models are far below the human majority vote: RoBERTa closes only about a third of the
gap between the always-sarcastic floor (0.250) and humans (0.613).

### 5.2 Computational cost

| Model | Training (s) | Inference (ms / 1,000 tweets) | Parameters |
|---|---|---|---|
| Rule-based cues | 3.7 (weight + threshold search) | 155 | 9 (8 cue weights + threshold) |
| TF-IDF + LR | 2.2 (all 10 grid fits) | 57 | 7,951 |
| RoBERTa-base | 325 (2 loss weightings × 4 epochs, GPU) | 2,720 (GPU) | 124,647,170 |

*Figure 3: `results/figures/runtime.png`.* All models were timed in the same Google Colab session:
the classical models on its CPU, RoBERTa on its GPU. RoBERTa has about 16,000 times as many
parameters as TF-IDF, takes about 150 times longer to train, and is about 50 times slower at
inference, even on a GPU. Without a GPU it is impractical: on an 8 GB laptop (Apple M2, MPS
backend), fine-tuning ran out of memory headroom and did not finish one epoch in 15 minutes. The
rule-based model is the slower classical model at inference, because it runs VADER and several
regular expressions per tweet in pure Python. Its 155 ms per 1,000 tweets is still fast in
absolute terms.

### 5.3 Interpretability

The rule-based model is fully transparent: `RuleBasedModel.explain()` lists which cues fired and
the evidence for each. Its weakness is coverage. On test, the most precise cue is interjections
(46.8% of tweets with "oh great"-style phrases are sarcastic, against a 14.3% base rate), but it
fires on only 11% of sarcastic tweets. Broad cues such as all-caps words (19.0% precision) and
punctuation (20.1%) barely beat the base rate (`results/error_analysis.md`, Section 3).

TF-IDF's learned weights give a ranked list of n-grams. The most sarcastic ones are evaluative or
reactive words (`love` +1.79, `fun`, `wow`, `oh`, `nice`, `cool`, `lol`, `love it`): the same
positive-word surface cue the rule-based model encodes by hand. The strongest non-sarcastic feature
is `url` (−2.78). Links are common among non-sarcastic training tweets but absent from the test
set, so this feature is a dataset artifact that cannot help at test time.

RoBERTa offers no comparably direct explanation. Its decisions can only be probed from outside,
which is what the next two sections do.

### 5.4 Robustness: author rephrasings

| Model | val pairwise acc. (129 pairs) | test pairwise acc. (200 pairs) | test: tweet flagged | test: rephrase flagged |
|---|---|---|---|---|
| Rule-based | 0.593 | 0.630 | 0.640 | 0.500 |
| TF-IDF + LR | 0.504 | 0.557 | 0.435 | 0.375 |
| RoBERTa-base (seed 42) | 0.659 | 0.685 | 0.455 | 0.155 |
| RoBERTa-base, mean ± SD of 3 seeds | 0.692 ± 0.045 | 0.695 ± 0.041 | – | – |
| Humans (Task C majority) | – | 0.970 | – | – |

*Figure 4: `results/figures/rephrase.png`.* The classical models barely tell a sarcastic tweet from
a plain restatement of the same content. TF-IDF is at chance on validation pairs (0.504) and barely
above it on test (0.557). Its score drops by only 0.02 to 0.04 from tweet to rephrase, because both
texts share the same topic words. The rule-based model does somewhat better (0.63), because
rephrasings tend to drop interjections and exaggeration, but it still flags half of the plain
rephrasings as sarcastic. RoBERTa separates the pairs best (0.70 averaged over seeds) and flags only
15% of rephrasings. It is sensitive to *how* something is said, not only to what it is about.
Still, it ranks about one pair in three the wrong way round, while humans pick the sarcastic member
of a pair 97% of the time.

### 5.5 Robustness: human-perceived difficulty

| Model | recall, easy (161) | recall, hard (39) | FP rate, non-sarcastic tweets clear to humans (1,036) | Cohen's κ with humans | Spearman ρ (score, human votes) |
|---|---|---|---|---|---|
| Rule-based | 0.745 | 0.487 | 0.486 | 0.099 | 0.155 |
| TF-IDF + LR | 0.497 | 0.205 | 0.262 | 0.150 | 0.170 |
| RoBERTa-base | 0.565 | 0.179 | 0.162 | 0.326 | 0.352 |

*Figure 5: `results/figures/human_agreement.png`.* This is the key result for our research
question. Read the "hard" column against the false-positive column: on sarcasm that most humans did
not recognize, every model flags tweets at about the rate at which it flags clearly sincere tweets
(rule-based 0.49 vs 0.49, TF-IDF 0.21 vs 0.26, RoBERTa 0.18 vs 0.16). In other words, **no model
detects human-hard sarcasm at all**. Their recall on these tweets is what they would get by
flagging tweets at random. All of RoBERTa's advantage is on sarcasm humans find easy: its recall
there (0.57) is more than three times its false-positive rate, the best ratio of the three models.

RoBERTa's errors are also the most human-like. Its agreement with the human majority is "fair"
(κ = 0.33) where the classical models' is only "slight" (κ ≤ 0.15). Its scores track the number of
annotators who said "sarcastic" (ρ = 0.35). It is also misled by the same sincere tweets that
mislead people: it flags 42% of the 164 non-sarcastic tweets most annotators called sarcastic,
against 16% of the rest.

### 5.6 Extension: training on minimal pairs

| Model | test F1 | test ROC-AUC | val pairwise acc. | test pairwise acc. | test: rephrase flagged |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.285 | 0.620 | 0.504 | 0.557 | 0.375 |
| TF-IDF + LR + rephrases | 0.259 | 0.607 | 0.721 | 0.662 | 0.145 |
| RoBERTa-base (3 seeds) | 0.378 ± 0.038 | 0.692 ± 0.020 | 0.692 ± 0.045 | 0.695 ± 0.041 | 0.143 ± 0.020 |
| RoBERTa-base + rephrases (3 seeds) | 0.342 ± 0.063 | 0.631 ± 0.055 | 0.933 ± 0.019 | 0.793 ± 0.058 | 0.052 ± 0.015 |

Adding the training rephrases as non-sarcastic examples improves the minimal-pair probe a lot.
RoBERTa's validation pairwise accuracy rises from 0.69 to 0.93, and it almost never flags a
rephrase. It does not improve sarcasm detection on the actual test set. Test F1 does not rise: on
seed 42 the two are tied (+0.003, 95% CI [−0.037, +0.044], p = 0.46), and on average the augmented
model is lower (0.342 vs 0.378) and far less stable (one seed falls to 0.271). For TF-IDF, F1 drops
(0.285 to 0.259) while its probe accuracy rises by a similar amount as RoBERTa's. The probe gain also shrinks from validation
(0.93) to the Task C test pairs (0.79).

The pattern suggests the models learn to recognize the *style* of the authors' rephrasings (plain,
literal paraphrases, written in the same session as the training rephrases) rather than sarcasm
itself. The probe rewards exactly that skill, so it overstates what the augmented models gained.
More broadly, this shows that a robustness probe stops being informative once a model is trained on
data drawn from the same distribution as the probe.

## 6. Error analysis

From `results/error_analysis.md` (seed-42 runs):

- **Overlap.** Of the 200 sarcastic test tweets, 51 are caught by all three models and 26 by none.
  RoBERTa catches 13 that neither classical model does; the rule-based model alone catches 50,
  mostly through its high flag rate. 54 non-sarcastic tweets are flagged by all three models.
- **Sarcasm without surface markers.** Tweets every model misses are deadpan statements whose
  sarcasm comes from world knowledge, often about politics, COVID or everyday life: "Masks work,
  that's why we don't have to wear them in pubs but do in shops!", "You can tell ted cruz cares
  about Texas. He came back from Cancun to be with his fellow Texans", "Another great patch guys,
  you fully used the test server!". No cue fires, the words are not ones that predict sarcasm, and
  RoBERTa gives them a probability of 0.02 to 0.07. Some were recognized by 4 or 5 of 5 humans.
- **Sincere tweets with sarcasm-like form.** Tweets every model flags often carry the surface
  marks of sarcasm while being sincere: emphatic positivity ("Aww yis - very cool to be on this
  list of awesome people!"), complaints with intensifiers, and ellipses or pleading punctuation.
- **Length.** The rule-based model's false-positive rate grows with tweet length, from 0.41 below
  10 words to 0.72 at 30 or more words, because longer tweets are more likely to contain *some*
  cue. TF-IDF's (0.20 to 0.29) and RoBERTa's (0.16 to 0.22) stay roughly flat.
- **Minimal pairs.** In the 24 Task C pairs that all three models rank the wrong way round, the
  sarcastic original is often a short, literal-sounding compliment and the rephrase is openly negative
  or emphatic ("Politicians are so honest it melts my heart" vs "Politicians are nothing more than
  a corrupt, vile, self-serving ..."; "What a glorious weather today" vs "the weather is gloomy,
  just raining and dull."). Recognizing the first as sarcastic needs world knowledge, and the
  rephrase's strongly negative wording may resemble the venting found in many sarcastic tweets.

## 7. Discussion

**Does sophistication help?** Yes, but modestly and in a specific way. RoBERTa beats the classical
models by 0.07 to 0.08 F1, a statistically reliable gain that holds across seeds. It is also the
only model that clearly separates a sarcastic tweet from its literal restatement, so it is not just
matching topics or a handful of cue words. Its judgments are closer to human ones: it finds the
same tweets easy and hard, and is fooled by the same sincere tweets.

**Does it recognize subtle sarcasm?** No. On the sarcasm that most annotators missed, RoBERTa is no
better than its own false-alarm rate. Neither is any other model, and the models fail on deadpan,
knowledge-dependent sarcasm that humans recognize easily. The pretrained model's extra knowledge
helps on sarcasm with recognizable framing, the kind people also find easy, but not where the
incongruity can only be seen with knowledge of the specific event or person. This supports our
hypothesis: what improves with sophistication is the ability to pick up richer *signals* of
sarcasm, not the inference that subtle sarcasm requires.

**Training on minimal pairs is not a shortcut to understanding.** Teaching the models the contrast
between sarcastic tweets and their rephrasings made them excellent at the rephrase probe and no
better (TF-IDF: worse) at detecting sarcasm in new tweets. Models readily learn whatever separates
the training contrast, here the paraphrase style. Probes built from the same kind of data cannot
then tell understanding from shortcut learning.

**Cost.** RoBERTa's gain comes at 16,000 times the parameters of TF-IDF, a GPU to train, roughly
50 times slower inference, and no direct explanation. For a use case where only overt sarcasm
matters and transparency is required, the rule-based detector's interjection cue (47% precision)
or TF-IDF's weights may be the more practical choice. Where accuracy matters, RoBERTa is the only
option of the three that beats the trivial always-sarcastic baseline by a clear margin.

## 8. Limitations

- **Class shift.** Validation is 25% sarcastic and test 14.3%, so thresholds and
  validation-selected hyperparameters do not transfer cleanly (we fix the learned models'
  thresholds at 0.5). Validation F1 overstates test F1 for every model.
- **Small validation set.** 129 sarcastic validation tweets make model selection noisy: RoBERTa's
  best epoch was the last one for every seed, and its validation F1 jumps between epochs (seed 42,
  weighted loss: 0.43, 0.34, 0.40, 0.47). More epochs or a larger learning-rate search might help.
- **Few seeds.** Three seeds give a rough estimate of training variance (SD 0.04 in test F1 for
  RoBERTa, 0.06 for the augmented variant), not a precise one. The paired tests use the seed-42
  runs only.
- **Small "hard" group.** Only 39 sarcastic test tweets count as hard for humans, so recall on that
  group has wide uncertainty (one tweet is 2.6 points).
- **Rephrase pairs are not perfectly minimal.** Authors sometimes add information or change the
  strength of the sentiment when rephrasing, so pairwise accuracy is an approximate probe of cue
  reliance, not a controlled intervention.
- **Domain and time.** Many tweets concern UK politics and COVID. The world knowledge they need is
  partly missing from RoBERTa's pretraining data, which was collected in 2019 and earlier. A model
  pretrained on recent tweets is a natural next step.

## 9. Conclusion

More sophisticated models do get better at intended sarcasm, but not at the subtle kind. A
fine-tuned RoBERTa beats handcrafted cues and TF-IDF by a statistically reliable margin, separates
sarcastic tweets from their literal rephrasings far better than they do, and errs in more
human-like ways. Its advantage, however, is confined to sarcasm that people also find easy. On
sarcasm that most people miss, it does no better than chance, like the simpler models, and all
models remain far below human performance. Training on minimal pairs improved the probe, not the
task. Recognizing subtle sarcasm seems to require context and world knowledge that none of these
models has, which makes it a target for future work.

## Contributions

- Alex Saidov: rule-based model, RoBERTa fine-tuning.
- Gokul Ramanan: TF-IDF + logistic regression, computational efficiency analysis.
- Shruthi Munusamy: evaluation pipeline, rephrasing experiment, error analysis, visualizations.

Code: https://github.com/dirizhablik/nlp-final-project

## References

[1] Abu Farha, I., Oprea, S. V., Wilson, S., & Magdy, W. (2022). SemEval-2022 Task 6: iSarcasmEval,
Intended Sarcasm Detection in English and Arabic. *SemEval 2022.*

[2] Abu Farha, I., Wilson, S. R., Oprea, S. V., & Magdy, W. (2022). Sarcasm Detection is Way Too
Easy! An Empirical Comparison of Human and Machine Sarcasm Detection. *Findings of EMNLP 2022.*

[3] Hutto, C. J., & Gilbert, E. (2014). VADER: A Parsimonious Rule-Based Model for Sentiment
Analysis of Social Media Text. *ICWSM.*

[4] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR.*

[5] Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach.
arXiv:1907.11692.

[6] Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP
System Demonstrations.*

[7] Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library.
*NeurIPS 2019.*
