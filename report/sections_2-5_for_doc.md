**2. Methodology**

**Data.** We use the English Subtask A data (sarcastic or not) of iSarcasmEval. Every method is tuned only on a stratified 15% validation split of the training file and scored once on the official test set, leaving 2,932 training tweets (25.0% sarcastic), 518 for validation (24.9%) and 1,400 for test (14.3%). Hence always predicting "non-sarcastic" gets 85.7% accuracy with an F1 of 0, and thresholds tuned on validation over-flag on test. Cleaning is minimal and shared by all methods. We drop one empty tweet and 17 duplicates, decode HTML, mask mentions and URLs as `<USER>` and `<URL>`, and keep case, punctuation and emoji.

**Rule-based detector.** Eight binary cues fire on sentiment contrast, interjections ("yeah right"), intensifiers, exaggeration ("best ever"), emphatic punctuation ("!!"), all-caps words, scare quotes and sarcasm emoji (🙃). Sentiment contrast fires when VADER (Hutto & Gilbert, 2014) finds mixed polarity or a positive word meets a negative situation ("monday," "traffic"). We checked the hand-written lexicons on the training split (e.g., dropping 😂, no more common in sarcastic tweets). The score is the sum of the weights of the cues that fire. A coordinate search over weights {0, 0.5, 1, 2} and the threshold, on validation F1, switched off scare quotes and set a threshold at which any single cue fires.

**TF-IDF + logistic regression.** Lowercased word unigrams and bigrams with sublinear TF-IDF weights (scikit-learn; Pedregosa et al., 2011) feed an L2-regularized logistic regression. A minimum document frequency of 2 leaves 7,950 features, and unseen n-grams are ignored. The tokenizer drops punctuation and emoji, so this model never sees "!!" or 🙄. A grid search over C ∈ {0.01, …, 100} × class weighting {none, balanced} chose C = 1, balanced. In an ablation, tuning the threshold raised validation F1 from 0.360 to 0.443 but cut test F1 from 0.285 to 0.272 because of the class shift, so we keep 0.5.

**RoBERTa.** We fine-tune `roberta-base` (Liu et al., 2019) with a classification head (Transformers, Wolf et al., 2020; PyTorch, Paszke et al., 2019). Its byte-level BPE has no unknown words, and it keeps case, punctuation and emoji, so it sees every cue the rules use. We use AdamW (learning rate 2e-5, batch size 16, 10% warmup) for up to 4 epochs, with plain or class-weighted cross-entropy, and keep the (loss, epoch) pair with the best validation F1 at a 0.5 threshold. Plain loss always collapsed to "never sarcastic" after one epoch. Fine-tuning is noisy with under 3,000 tweets, so we run three seeds on a Colab GPU and use seed 42 for the analyses.

**Ablation.** To test whether explicit contrast moves the learned models off surface cues, we retrain TF-IDF and RoBERTa with each training rephrasing added as a non-sarcastic example (+733 rows), with identical tuning.

**Evaluation.** Besides sarcastic-class F1, we report precision, recall and ROC-AUC, which needs no threshold and does not depend on the class mix, and compare models with a paired bootstrap (1,000 resamples). For robustness, *pairwise accuracy* is how often a model scores a sarcastic tweet above its rephrasing (chance = 0.5). A pair shares its topic and most of its words, so a topic detector scores near chance. The difficulty probe splits sarcastic tweets into *easy* (recognized by ≥ 3 of 5 annotators, 161) and *hard* (39). A model that detects hard sarcasm should flag hard tweets more often than sincere ones.

**3. Results**

*Table 1: Test performance (sarcastic class) and cost. RoBERTa is seed 42. Times include tuning.*

| Model | F1 | Prec. | Recall | ROC-AUC | Train (s) | ms / 1k tweets | Params |
|---|---|---|---|---|---|---|---|
| Always sarcastic | 0.250 | 0.143 | 1.000 | 0.500 | – | – | 0 |
| Rule-based | 0.300 | 0.191 | **0.695** | 0.654 | 3.7 | 155 | 9 |
| TF-IDF + LR | 0.285 | 0.211 | 0.440 | 0.620 | **2.2** | **57** | 7,951 |
| RoBERTa | **0.366** | **0.293** | 0.490 | **0.686** | 325 | 2,720 | 124.6M |
| Human majority | 0.613 | 0.495 | 0.805 | 0.906 | – | – | – |

**Performance.** RoBERTa is the only model clearly ahead (Table 1; 3-seed mean F1 0.378 ± 0.038). In paired bootstrap tests, its F1 beats the rules by +0.066 (95% CI [+0.018, +0.121], p = 0.004) and TF-IDF by +0.081 ([+0.033, +0.132], p < 0.001), and every seed beats both. Surprisingly, the classical models are tied (p = 0.26), although TF-IDF learns from 2,932 tweets and the rules from none. The rules flag 52% of tweets and TF-IDF 30%. The rules' near-chance validation ROC-AUC (0.535) suggests their test score partly reflects lucky cues. RoBERTa closes only a third of the gap to humans, and seven in ten of its flags are wrong, so in a product it should rank posts for review, not decide alone.

**Cost and interpretability.** RoBERTa has about 16,000 times as many parameters as TF-IDF, trains about 150 times slower and is 50 times slower at inference, even though it ran on a GPU and the classical models on CPU. Interpretability runs the other way. The rules are fully transparent, and that exposes their weakness. Their best cue, interjections, is 47% precise (base rate 14.3%) but fires on only 11% of sarcastic tweets, while all-caps and punctuation (19 to 20%) barely beat the base rate. TF-IDF's top sarcastic n-grams (*love* +1.79, *fun*, *wow*, *oh*, *nice*) are the positive-word cue the rules encode by hand. Its top non-sarcastic feature, `<URL>` (−2.78), is an artifact: the test set contains no links. RoBERTa can only be probed from outside.

*Table 2: Robustness on test (seed 42). "+ reph." rows are the ablation. FP rate: on the 1,036 tweets that authors and annotators judged sincere.*

| Model | Test F1 | Pairwise acc. | Rephrasings flagged | Recall, easy | Recall, hard | FP rate |
|---|---|---|---|---|---|---|
| Rule-based | 0.300 | 0.630 | 0.500 | **0.745** | 0.487 | 0.486 |
| TF-IDF + LR | 0.285 | 0.557 | 0.375 | 0.497 | 0.205 | 0.262 |
| TF-IDF + reph. | 0.259 | 0.662 | 0.145 | 0.391 | 0.154 | 0.212 |
| RoBERTa | **0.366** | 0.685 | 0.155 | 0.565 | 0.179 | **0.162** |
| RoBERTa + reph. | 0.363 | **0.860** | **0.055** | 0.609 | 0.205 | 0.192 |
| Humans | 0.613 | 0.970 | – | – | – | – |

**Robustness.** On rephrasing pairs (Table 2), TF-IDF is near chance, since a bag of words cannot see *how* something is said. The rules do better, as rephrasings drop interjections, but flag half of them. RoBERTa separates the pairs best (0.695 ± 0.041 over seeds) and flags only 16% of rephrasings, so it reads framing, not just topic, though it misorders a third of the pairs (humans: 3%).

The difficulty probe gives our central result. Recall on hard sarcasm against the false-positive rate is 0.49 vs. 0.49 for the rules, 0.21 vs. 0.26 for TF-IDF and 0.18 vs. 0.16 for RoBERTa. **No model flags human-hard sarcasm more often than clearly sincere tweets.** RoBERTa's whole advantage is on easy sarcasm, where its recall is 3.5 times its false-positive rate, and it agrees with the human majority most (Cohen's κ = 0.33 vs. ≤ 0.15). The 26 tweets every model misses are deadpan and need world knowledge ("Masks work, that's why we don't have to wear them in pubs but do in shops!"). RoBERTa scores them 0.02 to 0.07, though 4 or 5 of 5 annotators caught some.

**Ablation.** Training on minimal pairs improves the probe but not the task (Table 2). RoBERTa's pairwise accuracy rises to 0.86 on test and 0.93 on validation. Yet F1 does not improve (seed 42: 0.363 vs. 0.366, p = 0.46), and over three seeds it falls from 0.378 ± 0.038 to 0.342 ± 0.063. Hard sarcasm stays at chance (0.21 vs. 0.19). TF-IDF's probe score also rises while its F1 falls. The models learn the rephrasings' plain style, not sarcasm, so a probe stops being informative once training data comes from its distribution.

**4. Conclusion**

More sophisticated models do get better at intended sarcasm, but not at the subtle kind. RoBERTa's gains stop at sarcasm people find easy, and on hard sarcasm every model is at chance. Added capacity buys richer *signals* (framing, word order, emoji in context), not the world-knowledge inference subtle sarcasm needs. We recommend **RoBERTa** when accuracy matters and a GPU is available, for example to keep a sentiment pipeline from misreading sarcastic praise, as a triage tool. The **rule-based detector** fits settings that must explain every decision or lack data and compute, such as moderation tools that show why a post was flagged, and works as a cheap high-recall pre-filter. **TF-IDF** is the cheapest to train and retrain and is useful for auditing data (it exposed the `<URL>` artifact), but for sarcasm it is no better than hand-written rules.

**5. Future Work**

The missed tweets concern events after RoBERTa's 2019 pretraining (COVID, UK politics), so we would try a model pretrained on recent tweets, such as TimeLMs (Loureiro et al., 2022), conversational context or retrieved knowledge, and a prompted LLM as a fourth method. We would also give TF-IDF punctuation and emoji tokens, to test whether they explain the rules' recall, and build fairer probes from third-party rephrasings and more than 39 hard tweets. More seeds and threshold calibration for the class shift would make model selection more reliable.

**References**

Abu Farha, I., Oprea, S. V., Wilson, S., & Magdy, W. (2022a). SemEval-2022 Task 6: iSarcasmEval, intended sarcasm detection in English and Arabic. In *Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022)*.

Abu Farha, I., Wilson, S. R., Oprea, S. V., & Magdy, W. (2022b). Sarcasm detection is way too easy! An empirical comparison of human and machine sarcasm detection. In *Findings of the Association for Computational Linguistics: EMNLP 2022*.

Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. In *Proceedings of the International AAAI Conference on Web and Social Media (ICWSM)*.

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv:1907.11692*.

Loureiro, D., Barbieri, F., Neves, L., Espinosa Anke, L., & Camacho-Collados, J. (2022). TimeLMs: Diachronic language models from Twitter. In *Proceedings of ACL 2022: System Demonstrations*.

Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Riloff, E., Qadir, A., Surve, P., De Silva, L., Gilbert, N., & Huang, R. (2013). Sarcasm as contrast between a positive sentiment and negative situation. In *Proceedings of EMNLP 2013*.

Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. In *Proceedings of EMNLP 2020: System Demonstrations*.
