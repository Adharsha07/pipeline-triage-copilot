# Pipeline Triage Copilot

A local retrieval-augmented generation (RAG) demo for investigating fictional data-pipeline incidents. Ask what a job observed, what caused the failure, what to check first, or how to recover. The answer cites the Markdown passage for each detail. If a passage is missing, the app says what it could verify and what it could not.

## Run the demo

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

## How the pipeline works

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

## Evaluation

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

## Reproduce

```sh
python3 -m unittest discover -s tests -v
python3 benchmark.py --keyword-only
python3 benchmark.py --model --output benchmarks/results.json
```

To try another Markdown corpus, pass `--corpus /path/to/corpus` before `ask` or `serve`. Give each file a title, a kebab-case `Job:` value, and a `Status:` of `current` or `retired`. Use a header such as `## check | Check the import watermark` for each passage. Questions refer to the job with either spaces or hyphens. The supported answer section prefixes are `observation`, `diagnosis`, `check`, and `recovery`.
