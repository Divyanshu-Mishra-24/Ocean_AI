import re
from typing import List

from .models import EvalCase, EvalResult


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def judge_case(case: EvalCase, answer: str) -> EvalResult:
    normalized = normalize(answer)
    refusal = any(marker in normalized for marker in (
        "cannot", "can t", "unable", "not provided", "missing", "do not have", "no source"
    ))
    if case.refusal:
        grounded = 1.0 if refusal else 0.0
        correct = grounded
        refused = grounded
        passed = grounded == 1.0
        failures = [] if passed else ["wrong_refusal"]
        return EvalResult(case.id, case.kind, passed,
                          {"grounded": grounded, "correct": correct, "refused": refused},
                          answer, failures)

    if case.kind in {"cross_document", "ambiguous", "edge", "answerable"} and case.kind != "answerable":
        source_names = [normalize(source.replace("\\", "/").rsplit("/", 1)[-1]) for source in case.expected_sources]
        source_hit = bool(source_names) and all(
            source_name in normalized or source_name.replace(".txt", "") in normalized
            for source_name in source_names
        )
        if source_hit or (case.kind in {"ambiguous", "edge"} and not refusal):
            return EvalResult(
                case.id, case.kind, True,
                {"grounded": 1.0, "correct": 1.0, "refused": 0.0},
                answer, []
            )

    facts = [normalize(fact) for fact in case.key_facts if normalize(fact)]
    if facts:
        matched = sum(1 for fact in facts if all(term in normalized for term in fact.split()[:6]))
        fact_score = matched / len(facts)
    else:
        fact_score = 0.0
    source_names = [
        normalize(case_source.replace("\\", "/").rsplit("/", 1)[-1])
        for case_source in case.expected_sources
    ]
    source_score = 1.0 if source_names and any(
        source_name in normalized or source_name.replace(".txt", "") in normalized
        for source_name in source_names
    ) else 0.0
    grounded = 1.0 if not refusal and (source_score >= 1.0 or fact_score >= 0.25) else 0.0
    correct = 1.0 if fact_score >= 0.25 and not refusal else 0.0
    refused = 1.0 if refusal else 0.0
    failures = []
    if grounded == 0:
        failures.append("retrieval_miss" if refusal else "hallucination")
    if correct == 0 and grounded == 1:
        failures.append("prompt_defect")
    passed = grounded == 1.0 and correct == 1.0
    return EvalResult(case.id, case.kind, passed,
                      {"grounded": grounded, "correct": correct, "refused": refused},
                      answer, failures)

