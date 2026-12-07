# Point-in-time retrieval protocol

**Research question.** How much does incident and temporal eligibility change answer correctness and citation leakage under a three-passage budget? Does allocating one result per requested evidence type improve multi-source completeness?

## Corpus and split

The fixture generator expands eight hand-authored fictional pipeline scenarios into versioned evidence. Each service has a May and July incident, production and lab material, and historical, current, and backdated revisions. Some reviews never establish a cause. The same incident question can appear with two answer dates while its gold labels change.

The development split contains inventory and billing. The held-out split contains six distinct services. Both splits share the scenario generator and wording patterns. A held-out service tests structural transfer within the generator. An independently authored collection would be needed to measure transfer beyond those patterns.

## Comparisons

Every variant receives the structured job, environment, incident, event date, answer date, question, and requested evidence types. The top-three cutoff, extractive response assembly, corpus, and embedding model are fixed. Gold passage IDs are used only to score outputs.

| Variant | Candidate rule | Ranking |
| --- | --- | --- |
| Dense | Same job | Cosine similarity |
| RRF | Same job | BM25 and cosine rank fusion |
| Scoped RRF | Same job, environment, and incident or job-wide procedure | Same rank fusion |
| Temporal keyword | Scope, validity window, publication cutoff, revision, and authority | BM25 |
| Temporal RRF | Same temporal eligibility | Same rank fusion |
| Temporal faceted | Same temporal eligibility | Rank fusion with a slot per requested evidence type, then fill unused slots |

RRF uses the rank-based combination from Cormack, Clarke, and Büttcher. [SIGIR paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

Primary comparison: Temporal RRF vs. Scoped RRF on exact answer and ineligible citations. The scope-only control is an experimental baseline. The demo exposes only time-checked variants. Secondary comparisons measure the effect of scoping, keyword vs. hybrid ranking, and slot allocation.

## Scoring

- **Exact answer:** The outcome and set of cited passage IDs match the reference. Partial answers count as correct if they cite exactly the supported subset and flag the missing facet.
- **Complete retrieval:** Every required citation appears in the top three. Report the macro mean of Recall@3 and binary nDCG@3 on cases with at least one gold passage.
- **Ineligible exposure:** A returned passage fails a scope, publication, validity, revision, or authority check. Measure exposure separately from whether the answer actually cites that passage.
- **Correct abstention:** The system gives no citations for a case with no admissible supporting evidence.
- **Uncertainty:** Resample whole services with a fixed seed and 4,000 paired replicates to retain dependence among questions about the same service. Report percentile intervals as descriptive uncertainty within the synthetic fixture. Six held-out clusters give limited evidence about generalization.
- **Latency:** Measure ranking and answer assembly with warm in-process indexes and precomputed query embeddings. Separately report the wall-clock query embedding batch. The per-query measurements exclude model generation, network or UI overhead, and index loading.

The result JSON includes the full benchmarks, input fingerprint, model digest, case IDs, cited IDs, exclusion reasons, and per-slice summaries. The optional live Qwen selector is available for exploration. The controlled experiment uses extractive assembly in all variants.
