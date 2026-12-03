# R3 verification and publication review

Verified locally from submitted predictions: 1800 unique jobs, exact context plan reconstructed from six hash-checked R2 inputs and R2 retrieval traces; source and plan SHA-256 match generation provenance; EM/F1 recomputed for every prediction; summary.json exactly reproduced with original analysis code (2000 paired bootstrap resamples, seed 2026). No independent GPU inference replay was performed.

## Findings
- Gold-only F1 68.9905 vs no-RAG 20.9343 (+48.0562 pp, 95% CI [42.7859,53.4901]); system instructions differ between these conditions.
- Gold+distractors F1 60.7811 vs gold-only (-8.2094 pp, CI [-12.4416,-4.5408]); EM transitions correct-to-wrong 28, wrong-to-correct 11. Non-gold does not imply irrelevant. Mean prompt lengths 286.24 vs 1423.34 tokens; length/content effects confounded.
- Broadcast F1 54.8711, normalized fixed-6 54.6489, normalized score-mass 54.0933. Adaptive minus fixed F1 -0.5556 pp, CI [-1.4444,0]. No demonstrated adaptive superiority or formal equivalence.
- Gold-only EM 162/300. Broadcast full-evidence EM 123/235; fixed-6 121/230; score-mass 120/228. Conditional subsets differ.
- Bridge 253, comparison 47; subgroup findings exploratory. All CIs pointwise, not multiplicity-adjusted.
- R2 sample is reconstructed/transductive with original query overlap unknown. No generalization to other SLMs, datasets or four-hop questions established. No graph-expansion generation ablation in R3.

## Suggested manuscript text
On the reconstructed HotpotQA evaluation (300 questions), oracle gold-only context yielded 54.00% EM and 68.99% answer F1, versus 11.67% and 20.93% without retrieval. Adding eight non-gold broadcast passages after the two gold passages reduced F1 by 8.21 percentage points (paired 95% bootstrap CI [-12.44,-4.54]). This contrast jointly varies context content and length and does not isolate a causal distractor effect. Under normalized routing, score-mass and fixed-six retrieval yielded 54.09% and 54.65% answer F1, respectively (difference -0.56 pp, CI [-1.44,0.00]). These results do not establish a quality advantage for adaptive fanout. Even oracle context did not ensure exact-match success, motivating further analysis of answer extraction, reasoning and evaluation limitations.

## Release gate
Preserve original runner unchanged (hash recorded in generation provenance); pin Qwen revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306; include exact prompt templates, environment and query-level metrics. Keep full predictions/context plans and frozen data separate until third-party license and attribution review. Publish source, aggregate tables, tests, checksums, reconstruction instructions and explicit limitations. Source alone cannot reproduce exact R2 inputs. Verify author metadata, review anonymity policy, and run clean-environment replay before public tag. Do not claim a GitHub release has been published. R4 priorities: offline reproduction command, clean CI, data acquisition/attribution, graph ablation on identical retrieval budgets if graph claims retained, context length/order controls if causal distractor claim retained.
