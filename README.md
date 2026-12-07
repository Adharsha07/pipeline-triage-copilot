# Pipeline Triage Copilot

A point-in-time RAG system for investigating data-pipeline incidents. It distinguishes **when a run occurred** from **what the investigator could have known on a given date**. A backdated correction can apply to a July incident once it is published in August. An answer as of July can only use the earlier revision, with an explicit gap if the cause was still unconfirmed.

## Run the timeline demo

Python 3.10 or later and local Ollama are sufficient for the full study. Run these from the repository root with Ollama running.

```sh
ollama pull nomic-embed-text
python3 -m study index --embeddings
python3 -m study serve
```

Open [the timeline demo](http://127.0.0.1:8785). The default settlement example compares July 18 with September 1. The first date has a confirmed execution log and a gap where the cause belongs. The later date can cite the incident review and the revised recovery procedure. Expand the retrieval trace to inspect the excluded passage counts and the citation trace to view dates and content fingerprints.

For reproducible scripts, pass the two dates and requested evidence types explicitly:

```sh
python3 -m study ask "What did the settlement run record, and what caused it?" \
  --job settlement-rollup --incident jul-incident \
  --event 2025-07-16 --as-of 2025-07-18 \
  --need observation --need diagnosis
```

For a Python-only path, build a separate index with `python3 -m study --db .study/keyword.sqlite index` and pass `--db .study/keyword.sqlite` before `ask` or `serve`. Indexes are immutable. Use a new path when replacing an index or changing embedding models. The keyword-only index uses temporal BM25.

## Architecture

```mermaid
flowchart LR
    A["Versioned incident fixtures"] --> B["SQLite evidence snapshot and model digest"]
    Q["Question + incident + event date + answer date"] --> C["Scope, effective window, publication cutoff, supersession"]
    B --> C
    C --> D["BM25 and dense ranking"]
    D --> E["Rank fusion and one slot per requested evidence type"]
    E --> F["Verified citation IDs and missing evidence"]
```

The immutable snapshot stores 126 evidence records with revision, environment, incident, and ISO dates, plus optional 768-dimensional embeddings. The system excludes wrong-scope, unpublished, inapplicable, superseded, and provisional evidence **before** ranking. Documented causes require confirmed incident evidence. The answer quotes admitted passages and includes revision, dates, and a SHA-256 text hash. The optional `ask --model` adds local Qwen evidence selection with validated IDs.

## Held-out study

The [study protocol](study/PROTOCOL.md) compares six retrieval configurations on a 96-case benchmark. The development split covers two services and 24 questions. The held-out split covers six different services and 72 questions.

| Method | Complete retrieval | Mean Recall@3 | nDCG@3 | Exact answers | Queries citing ineligible evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 16/54 | 0.404 | 0.289 | 11/72 | 55 |
| RRF | 9/54 | 0.269 | 0.200 | 7/72 | 59 |
| Scoped RRF | 23/54 | 0.543 | 0.417 | 25/72 | 38 |
| Temporal keyword | 35/54 | 0.762 | 0.548 | 53/72 | 0 |
| Temporal RRF | 40/54 | 0.867 | 0.680 | 58/72 | 0 |
| Temporal faceted | 50/54 | 0.957 | 0.962 | 68/72 | 0 |

**Effect of enforcing time.** With rank fusion and scope fixed, adding the time and revision checks increased exact answers by 45.8 percentage points. The paired service bootstrap gave a descriptive 95% interval of +38.9 to +52.8 points. All temporal methods correctly abstained on all 18 cases with no gold evidence.

**Remaining ranking error.** All four faceted misses were from the usage-meter service. An eligible routine-monitoring note ranked above the more useful runbook check. This shows that temporal eligibility and relevance are separate problems. Faceting added 13.9 points of exact-answer accuracy over Temporal RRF. The descriptive interval for the difference in macro recall includes zero.

**What the study measures.** These are synthetic service-level holdouts. The splits share document shapes and question templates, and the API receives the incident metadata and requested facets. The results measure retrieval under those conditions. The benchmark disables Qwen to keep response assembly fixed across the variants. See the [case-level results](study/held-out-results.json) for citations, rejected ranks, per-slice outcomes, timing, model digest, and paired differences.

```sh
python3 -m unittest discover -s tests -v
python3 -m study evaluate --split dev
python3 -m study evaluate --split test --output study/held-out-results.json
```

## Original baseline

The original small Markdown demo is available below for comparison. It covers a simpler setup with a fixed current runbook and one local app.

### Run the original demo

Use Python 3.10 or later. The keyword path uses only the standard library.

```sh
python3 cli.py serve
```

Open [the local demo](http://127.0.0.1:8784). Try the default question, then **Missing cause**. The second example finds no verified explanation for the inventory timeout.

The terminal also exposes the retrieval boundary. This query uses two evidence sources with semantic search:

```sh
python3 cli.py ask "What went wrong with the inventory sync, and what should I check first?" --method semantic
```

To enable semantic search and hybrid search, run Ollama on the same machine and install its embedding model. Add Qwen if you want to try its optional evidence selector.

```sh
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b-instruct
python3 cli.py serve --embeddings
# Add --model to enable Qwen evidence selection.
```

### How the original pipeline works

```mermaid
flowchart LR
  A["Markdown corpus"] --> B["Section chunks with source, job, and status"]
  Q["Question with a named job"] --> C["Job and evidence-type checks"]
  B --> D["BM25, embedding search, or rank fusion"]
  C --> D
  D --> E["Top 3 passages"]
  E --> F["Extractive selection or validated Qwen selection"]
  F --> G["Cited details and explicit missing evidence"]
```

- **Ingest.** Each file declares a job and status. Markdown headings define stable passage IDs. The retired runbook is excluded before indexing.
- **Retrieve.** The question names one indexed job. BM25 scores word overlap, semantic search compares local embeddings, and hybrid search combines both rankings with reciprocal rank fusion.
- **Answer.** The app separates observed failures, documented causes, first checks, and recovery guidance. The extractive path selects matching passages. The optional Qwen path selects IDs from the same retrieved evidence. Application code validates each ID against its evidence type and quotes from the original source. Unsupported requests and missing passages produce explicit abstentions or partial answers.

### Original evaluation

The [frozen questions](benchmarks/questions.json) include requests that need two sources, an incident with no confirmed cause, and out-of-scope questions. Both models ran locally. Each method had the same indexed passages, job filter, and top-three cutoff.

| Workflow | Complete retrieval | Gold passages found | MRR@3 | Exact answers | Correct abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 + extractive | 9/15 | 12/18 | 0.6556 | 14/20 | 5/5 |
| Semantic + extractive | 13/15 | 15/18 | 0.7667 | 18/20 | 5/5 |
| Hybrid + extractive | 12/15 | 15/18 | 0.7889 | 17/20 | 5/5 |
| Hybrid + Qwen | 12/15 | 15/18 | 0.7889 | 16/20 | 5/5 |

**Complete retrieval** means every required passage made the top three. **MRR@3** rewards a higher rank for the first required passage. An **exact answer** has both the expected outcome and the exact set of required citations. The five abstention cases are counted separately from cases with required passages. The [case-level results](benchmarks/results.json) include ranked and cited IDs for every method.

Semantic search found the full set of passages most often. Hybrid search ranked the first useful passage slightly higher on average, but it missed the log when asked to combine the inventory failure with the first check. Qwen made 14 selections with no validation fallbacks. It declined to cite available evidence on settlement case S05, reducing exact answers by one versus hybrid extraction.

The corpus is synthetic, with 10 files and 16 indexed passages. The questions were written for these files and only three jobs are supported. The vocabulary rules cover a bounded set of request types. This benchmark measures a small demo and does not establish reliability on real incident traffic. The app returns documented guidance for review and does not execute recovery steps.

### Reproduce the original evaluation

```sh
python3 -m unittest discover -s tests -v
python3 benchmark.py --keyword-only
python3 benchmark.py --model --output benchmarks/results.json
```

To try another Markdown corpus, pass `--corpus /path/to/corpus` before `ask` or `serve`. Give each file a title, a kebab-case `Job:` value, and a `Status:` of `current` or `retired`. Use a header such as `## check | Check the import watermark` for each passage. Questions refer to the job with either spaces or hyphens. The supported answer section prefixes are `observation`, `diagnosis`, `check`, and `recovery`.
