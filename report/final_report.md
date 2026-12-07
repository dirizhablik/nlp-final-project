# Surface Cues or Understanding? Comparing Rule-Based, Statistical and Transformer Models on Intended Sarcasm

Alex Saidov, Gokul Ramanan, Shruthi Munusamy

> **Draft.** Every number below comes from `results/`. Gaps marked **[TODO: RoBERTa]** are
> filled in after the Colab run (`notebooks/02_roberta_colab.ipynb`). Regenerate the tables with
> `python -m src.analysis.results_table --format latex` and the figures with
> `python -m src.analysis.plots`.

## Abstract

Sarcasm is hard for NLP because what a post literally says often contradicts what it means. We ask
whether more sophisticated models get better at recognizing *subtle* intended sarcasm, or whether
their gains come mostly from surface cues. On the English iSarcasmEval benchmark (SemEval-2022
Task 6, Subtask A), where labels come from the authors themselves, we compare a handcrafted
rule-based cue detector, TF-IDF with logistic regression, and fine-tuned RoBERTa-base. Beyond
sarcastic-class F1, we use two robustness probes: minimal pairs formed by each sarcastic tweet and
its author's non-sarcastic rephrase, and a split of the test set by how many of five human
annotators recognized the sarcasm. The rule-based model reaches F1 0.300 and TF-IDF 0.285, with
overlapping confidence intervals, both far below the human majority vote (0.613). Both also fail
the minimal-pair test: TF-IDF ranks a tweet above its rephrase in only 56% of test pairs, against
97% for humans, and both catch far less of the sarcasm that humans find hard.
**[TODO: RoBERTa: one sentence on whether it closes these gaps.]**

## 1. Introduction

A post like "Love waiting an hour for the bus in the rain" uses positive words to express
frustration. A model that relies on sentiment words, punctuation or other surface cues may do well
on overt sarcasm and still fail on subtler cases, where the meaning depends on context or shared
world knowledge.

We compare three methods from distinct paradigms: a handcrafted rule-based detector, a
statistical classifier (TF-IDF features with logistic regression), and a fine-tuned pretrained
transformer (RoBERTa-base). We evaluate them along four axes:

1. **Predictive performance:** F1 on the sarcastic class (the official Subtask A metric), plus
   precision, recall, accuracy, macro-F1, ROC-AUC and bootstrapped confidence intervals.
2. **Computational cost:** training time, inference time and model size.
3. **Interpretability:** how easily a decision can be traced back to features of the input.
4. **Robustness to subtle sarcasm:** author-written non-sarcastic rephrasings and third-party
   human annotations.

A high F1 alone cannot tell us whether a model understands sarcasm or exploits cues that happen to
correlate with it. That is why the robustness axis is central to our question. A model that wins
on F1 may also be impractical if it is expensive to run or impossible to explain, so cost and
interpretability round out the picture.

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

We held out a stratified 15% of the official training file as validation for all tuning, and used
the official test set once per final model. Preprocessing is minimal, to keep the cues the
rule-based model relies on. We drop one empty tweet and 17 duplicates (all copies of 5 texts with
conflicting labels, plus extra copies of repeated tweets), decode HTML entities, replace user
mentions and URLs with `<USER>` and `<URL>`, and keep emoji, capitalization and punctuation.

Two properties shape the evaluation. First, the classes are imbalanced: always predicting
"non-sarcastic" gives 85.7% test accuracy and an F1 of 0. Second, the sarcastic share drops from
25% in training to 14.3% in test, so a decision threshold tuned on validation over-flags on test.
We keep the official test distribution so results stay comparable with the shared task and with
human performance, and treat the shift as a known limitation (Section 8).

Each sarcastic training tweet also has an author-written **non-sarcastic rephrasing** with the same
meaning. The test set has 200 such pairs (Task C), and **third-party annotations** [2] give, for
every test tweet, how many of five annotators judged it sarcastic.

## 3. Methods

**Baselines.** A majority-class model (always non-sarcastic) and an always-sarcastic model. The
latter's F1 (0.250 on test, 2p/(1+p) for sarcastic share p) is the floor for the primary metric.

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
lowered test F1 to 0.272, the class-shift effect above. The default tokenizer drops punctuation and
emoji, so TF-IDF cannot see cues such as "!!" or 🙄. The selected model uses C = 1 with balanced
class weights.

**RoBERTa.** We fine-tune `roberta-base` [5] with a binary classification head (Hugging Face
Transformers [6], PyTorch [7]): AdamW, learning rate 2e-5, batch size 16, weight decay 0.01, 10%
linear warmup, gradient clipping at 1.0, up to 4 epochs, sequences truncated at 128 tokens (well
above the longest tweet). We train twice, with plain and with class-weighted ("balanced")
cross-entropy, and keep the single (weighting, epoch) with the best validation F1. As with TF-IDF,
the threshold on P(sarcastic) stays at 0.5. **[TODO: RoBERTa: selected weighting and epoch, from
`results/roberta/val.json` → `model_report.best_params` and `history`.]**

## 4. Evaluation protocol

All tuning (thresholds, hyperparameters, epoch selection) uses the fixed validation split, and the
test set is scored once per final configuration (`src/run.py` never refits on `--split test`).
All randomness is seeded. Confidence intervals are 1,000-resample percentile bootstraps over test
tweets. Because F1 depends on the class mix, we compare models only within a split, and report
ROC-AUC (0.5 = chance, independent of the mix) as the threshold-free ranking measure.

**Rephrasing probe.** For each (sarcastic tweet, author rephrase) pair we report *pairwise
accuracy*: the share of pairs where the model scores the tweet above its rephrase (ties count
half; 0.5 = chance). This is Subtask C's question, and it needs no threshold. Topic and vocabulary
are largely shared within a pair, so a model that only recognizes sarcasm-prone topics should land
near 0.5. We also report how often each text is flagged at the model's threshold.

**Human-difficulty probe.** A sarcastic test tweet is *easy* when at least 3 of 5 annotators
recognized it (161 tweets) and *hard* otherwise (39). We compare recall on the two groups and the
models' agreement with the human majority (Cohen's κ).

## 5. Results

### 5.1 Predictive performance

| Model | F1 (sarc.) | F1 95% CI | Precision | Recall | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Majority class | 0.000 | – | 0.000 | 0.000 | 0.857 | 0.462 | 0.500 |
| Always sarcastic | 0.250 | [0.222, 0.278] | 0.143 | 1.000 | 0.143 | 0.125 | 0.500 |
| Rule-based cues | 0.300 | [0.262, 0.338] | 0.191 | 0.695 | 0.537 | 0.477 | 0.654 |
| TF-IDF + LR | 0.285 | [0.239, 0.329] | 0.211 | 0.440 | 0.685 | 0.542 | 0.620 |
| RoBERTa-base | **[TODO]** | | | | | | |
| Human majority (5 annotators) | 0.613 | [0.562, 0.656] | 0.495 | 0.805 | 0.855 | 0.762 | 0.906 |

*Figure 1: `results/figures/metric_comparison.png`. Figure 2: `results/figures/confusion_matrices.png`.*

The two classical models trade off against each other. The rule-based detector has the higher
sarcastic F1 (0.300 vs 0.285), recall (0.695 vs 0.440) and test ROC-AUC (0.654 vs 0.620). TF-IDF
is the more balanced classifier, with higher macro-F1 (0.542 vs 0.477), precision and accuracy.
Their F1 intervals overlap heavily, so neither is clearly better on the primary metric, and
TF-IDF's interval includes the always-sarcastic floor. The rule-based model's recall comes at a
cost: firing on any single cue, it flags 52% of test tweets (TF-IDF: 30%). Its validation ROC-AUC
of 0.535 is close to chance, which suggests its stronger test ranking partly reflects cues that
happen to suit the test tweets. Both models remain far below the human majority vote.
**[TODO: RoBERTa: compare with the two classical models and the human F1, citing CIs.]**

### 5.2 Computational cost

| Model | Training (s) | Inference (ms / 1k tweets) | Parameters |
|---|---|---|---|
| Rule-based cues | 0.8 (weight + threshold search) | 50 | 9 (8 cue weights + threshold) |
| TF-IDF + LR | 0.5 (all 10 grid fits) | 7.6 | 7,951 |
| RoBERTa-base | **[TODO]** (2 weightings × 4 epochs, GPU) | **[TODO]** | 124,647,170 |

*Figure 3: `results/figures/runtime.png`.* The classical timings above are from a laptop CPU
(Apple M2). **[TODO: state the Colab GPU, and use the timings from the Colab run, which retrains
all models on one machine.]** RoBERTa has about 16,000 times as many parameters as TF-IDF and needs
a GPU to train in reasonable time: on the 8 GB laptop with Apple's MPS backend, fine-tuning swapped
memory and did not finish one epoch in 15 minutes. The rule-based model is the slower classical
model at inference, because it runs VADER and several regular expressions per tweet in pure
Python, but it still scores about 20,000 tweets per second.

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
for example with the minimal pairs below. **[TODO: optionally add one or two RoBERTa
examples.]**

### 5.4 Robustness: author rephrasings

| Model | val pairwise acc. (129) | test pairwise acc. (200) | test: tweet flagged | test: rephrase flagged |
|---|---|---|---|---|
| Rule-based | 0.593 | 0.630 | 0.640 | 0.500 |
| TF-IDF + LR | 0.504 | 0.558 | 0.435 | 0.375 |
| RoBERTa-base | **[TODO]** | **[TODO]** | **[TODO]** | **[TODO]** |
| Humans (Task C majority) | – | 0.970 | – | – |

*Figure 4: `results/figures/rephrase.png`.* This is the clearest evidence that the classical models
rely on surface cues. TF-IDF is at chance on validation pairs (0.504) and barely above it on test
(0.558). Its mean score drops by only 0.02 to 0.04 from tweet to rephrase, so it scores what the
pair is *about*, which both texts share, not how it is said. The rule-based model does better
(0.63) because rephrasings tend to drop interjections and exaggeration, but it still flags half of
the plain rephrasings as sarcastic. Humans pick the sarcastic member of a pair 97% of the time. In
46 of 200 test pairs, both classical models score the rephrase at least as high as the sarcastic
tweet. **[TODO: RoBERTa: does it separate the pairs? If it is well above 0.6, that is the main
evidence that it uses more than surface cues.]**

### 5.5 Robustness: human-perceived difficulty

| Model | recall, easy (161) | recall, hard (39) | Cohen's κ with human majority | Spearman ρ(score, human votes) |
|---|---|---|---|---|
| Rule-based | 0.745 | 0.487 | 0.099 | 0.155 |
| TF-IDF + LR | 0.497 | 0.205 | 0.150 | 0.170 |
| RoBERTa-base | **[TODO]** | **[TODO]** | **[TODO]** | **[TODO]** |

*Figure 5: `results/figures/human_agreement.png`.* Both classical models lose most on sarcasm that
humans also miss: TF-IDF's recall falls from 0.50 to 0.21, the rule-based model's from 0.75 to
0.49, and recall broadly rises with the number of annotators who recognized the sarcasm. On
non-sarcastic tweets, the models are only slightly more likely to flag the 164 tweets that misled
the human majority (rule-based 51% vs 49%, TF-IDF 35% vs 26%). Overall agreement with humans is
only slight (κ ≈ 0.1 to 0.15): the models err on many tweets that humans find easy.

## 6. Error analysis

From `results/error_analysis.md`:

- **Overlap.** Of the 200 sarcastic test tweets, 39 are missed by both classical models, 66 caught
  by both, 73 only by the rule-based model and 22 only by TF-IDF. 147 non-sarcastic tweets are
  flagged by both. **[TODO: RoBERTa: how many tweets are missed by all three, and how many only
  RoBERTa catches.]**
- **Sarcasm without surface markers.** Tweets every model misses are mostly deadpan statements
  whose sarcasm comes from world knowledge, often about politics or COVID: "Masks work, that's why
  we don't have to wear them in pubs but do in shops!", "Boris Johnson is a great leader and all
  his team stick to the covid rules". Several of these were recognized by 4 or 5 of 5 humans. No
  cue fires, and the words are not topic words that predict sarcasm.
- **Sincere tweets with sarcasm-like form.** Tweets every model flags often carry the surface
  marks of sarcasm while being sincere: emphatic positivity ("Aww yis - very cool to be on this
  list of awesome people!"), complaints with intensifiers ("It's really annoying how often the
  travel requirements ... are changing. I'm really stressed ..."), and ellipses or pleading
  punctuation.
- **Length.** The rule-based model's false-positive rate grows with tweet length, from 0.41 below
  10 words to 0.72 at 30+ words, because longer tweets are more likely to contain *some* cue.
  TF-IDF's false-positive rate stays between 0.20 and 0.29.
- **Minimal pairs.** In pairs that both models get wrong, the rephrase is often more negative or
  emphatic than the sarcastic original ("such a good morning, computer froze ... Can the week
  honestly get any better than this!!" vs "Such a bad start to the day ... Get me to five o'clock
  ASAP"), so sentiment-driven cues point the wrong way.

**[TODO: RoBERTa: which of these error types it fixes, and its own characteristic errors (sample
from `results/roberta/test_predictions.csv`).]**

## 7. Discussion

**[TODO: finish once RoBERTa results are in. Points to cover:]**

- Whether RoBERTa's F1 gain over the classical models, if any, is outside the bootstrap CIs.
- Whether its gain is concentrated on hard tweets and minimal pairs (evidence of understanding)
  or on easy tweets (evidence of better surface-cue learning).
- The cost–benefit trade-off: about 16,000× the parameters of TF-IDF, a GPU to train, and no
  direct explanation, against whatever it gains on the robustness probes.

The classical results already support part of our hypothesis. Handcrafted and learned surface
cues both carry some signal (test ROC-AUC 0.62 to 0.65), but neither separates a sarcastic tweet
from a plain rephrase of the same content, and both fail most where sarcasm depends on context.

## 8. Limitations

- **Class shift.** Validation is 25% sarcastic and test 14.3%, so thresholds and
  validation-selected hyperparameters do not transfer cleanly (we fix the learned models'
  thresholds at 0.5).
- **Small validation set.** 129 sarcastic validation tweets make model selection noisy. The
  rule-based model's validation ROC-AUC (0.535) differs a lot from its test ROC-AUC (0.654).
- **One seed.** Each model is trained once. RoBERTa's results in particular vary with the seed;
  the confidence intervals capture test-sample variance, not training variance.
  **[TODO: if time allows, rerun RoBERTa with 2 more seeds.]**
- **Rephrase pairs are not perfectly minimal.** Authors sometimes add information or change the
  strength of the sentiment when rephrasing, so pairwise accuracy is an approximate probe of cue
  reliance, not a controlled intervention.
- **Domain and time.** Many tweets concern UK politics and COVID. The world knowledge they need is
  partly missing from RoBERTa's pretraining data, which was collected in 2019 and earlier.

## 9. Conclusion

**[TODO: two or three sentences answering the research question, once RoBERTa is in.]**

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
