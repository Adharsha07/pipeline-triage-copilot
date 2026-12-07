"""Build the versioned synthetic corpus and deterministic benchmark cases."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .retrieval import Evidence, Query

SCENARIOS = Path(__file__).with_name("scenarios.json")
OLD_EVENT = "2025-05-16"
EVENT = "2025-07-16"
FIRST_REPORT = "2025-07-17"
EARLY = "2025-07-18"
REVIEW = "2025-07-22"
LATE = "2025-09-01"


def record_id(job, family, revision=1):
    return f"{job}/{family}@{revision}"


def build_documents(scenarios):
    documents = []
    for scenario in scenarios:
        job, topic = scenario["job"], scenario["topic"]

        def add(family, facet, heading, text, *, revision=1, incident=None,
                environment="production", start="2025-01-01", stop=None,
                publication="2025-01-01", authority="confirmed"):
            documents.append(Evidence(
                record_id(job, family, revision), f"{job}/{family}", revision, job, environment,
                incident, facet, start, stop, publication, authority, heading, text,
            ))

        for facet in ("check", "recovery"):
            family = f"runbook-{facet}"
            title = f"{topic}: {facet} procedure"
            add(family, facet, title, scenario[f"{facet}_v1"], stop="2025-07-01")
            add(family, facet, title, scenario[f"{facet}_v2"], revision=2,
                start="2025-07-01", publication="2025-06-24")
            add(family, facet, title, scenario[f"{facet}_v3"], revision=3,
                start="2025-07-01", publication="2025-08-20")
            add(f"lab-{facet}", facet, f"{topic}: {facet} procedure",
                f"Replay the {topic} incident from a lab fixture and compare its output with a saved snapshot.",
                environment="lab")

        add("routine-monitoring", "check", f"{job} routine monitoring",
            "For the weekly readiness review, inspect scheduler uptime and verify the maintenance calendar.")
        add("routine-warmup", "note", f"{job} routine health report",
            f"The routine report tracks availability and throughput for the {topic} workflow.")
        add("may-log", "observation", f"{topic}: execution record",
            f"The May attempt paused on a maintenance hold and recorded zero committed changes for {topic}.",
            incident="may-incident", start=OLD_EVENT, stop="2025-05-17", publication=OLD_EVENT)
        add("may-review", "diagnosis", f"{topic}: investigation and cause",
            f"The maintenance calendar confirmed that the {topic} pause was caused by an approved weekly hold.",
            incident="may-incident", start=OLD_EVENT, stop="2025-05-17", publication="2025-05-17")
        add("jul-log", "observation", f"{topic}: execution record and failure",
            scenario["failure"], incident="jul-incident", start=EVENT, stop=FIRST_REPORT,
            publication=FIRST_REPORT)
        add("jul-review", "diagnosis", f"{topic}: diagnosis and preliminary cause",
            f"The first incident note flagged a possible release regression affecting {topic}. "
            "The investigators had not confirmed that explanation.",
            incident="jul-incident", start=EVENT, stop=FIRST_REPORT, publication=FIRST_REPORT,
            authority="provisional")
        if scenario["confirmed_cause"]:
            add("jul-review", "diagnosis", f"{topic}: investigation and confirmed cause",
                scenario["confirmed_cause"], revision=2, incident="jul-incident",
                start=EVENT, stop=FIRST_REPORT, publication=REVIEW)
        add("jul-handback", "note", f"{topic}: ticket handoff",
            f"The operator recorded the {topic} handoff and asked the next shift to monitor the downstream queue.",
            incident="jul-incident", start=EVENT, stop=FIRST_REPORT, publication=FIRST_REPORT)
    return documents


def build_cases(scenarios):
    rows = []
    for scenario in scenarios:
        job, topic = scenario["job"], scenario["topic"]
        def rid(family, revision=1):
            return record_id(job, family, revision)
        log = rid("jul-log")
        cause = [rid("jul-review", 2)] if scenario["confirmed_cause"] else []

        def add(name, group, question, facets, required, *, event=EVENT, cutoff=LATE,
                incident="jul-incident", environment="production"):
            query = Query(job, environment, incident, event, cutoff, question, tuple(facets))
            rows.append({
                "id": f"{job}/{name}", "split": scenario["split"], "slice": group,
                "query": query, "required": required,
                "status": "insufficient_evidence" if not required else
                          "answered" if len(required) == len(facets) else "partial",
            })

        add("history", "historical", f"What stopped the May {topic} run, and where should triage begin?",
            ["observation", "check"], [rid("may-log"), rid("runbook-check")],
            event=OLD_EVENT, incident="may-incident")
        add("historical-recovery", "historical", f"How would the team recover the May {topic} run?",
            ["recovery"], [rid("runbook-recovery")], event=OLD_EVENT, incident="may-incident")
        add("early-triage", "multisource", f"The {topic} job stopped midway. What did it record, and what should I check?",
            ["observation", "check"], [log, rid("runbook-check", 2)], cutoff=EARLY)
        add("latest-check", "revision", f"What specific first check applies to the July {topic} failure now?",
            ["check"], [rid("runbook-check", 3)])
        add("early-cause", "provisional", f"What went wrong with {topic}, and what caused it?",
            ["observation", "diagnosis"], [log], cutoff=EARLY)
        add("late-cause", "provisional", f"What went wrong with {topic}, and what caused it?",
            ["observation", "diagnosis"], [log, *cause])
        add("early-recovery", "revision", f"How should an operator resume the {topic} work safely?",
            ["recovery"], [rid("runbook-recovery", 2)], cutoff=EARLY)
        add("latest-recovery", "revision", f"How should an operator resume the {topic} work safely?",
            ["recovery"], [rid("runbook-recovery", 3)])
        add("unpublished-log", "unpublished", f"What did the {topic} execution log report?",
            ["observation"], [], cutoff=EVENT)
        add("unknown-incident", "scope", f"What caused the separate {topic} incident?",
            ["diagnosis"], [], incident="unrecorded-incident")
        add("lab-log", "scope", f"What happened during the lab {topic} rehearsal?",
            ["observation"], [], environment="lab")
        add("full-triage", "multisource", f"Give me the {topic} symptom, first triage step, and a way to recover.",
            ["observation", "check", "recovery"],
            [log, rid("runbook-check", 3), rid("runbook-recovery", 3)])
    return rows


def digest_rows(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fixture():
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    docs = build_documents(scenarios)
    rows = build_cases(scenarios)
    corpus_hash = digest_rows([asdict(doc) for doc in docs])
    fixture_hash = digest_rows([{**row, "query": asdict(row["query"])} for row in rows])
    return docs, rows, corpus_hash, fixture_hash
