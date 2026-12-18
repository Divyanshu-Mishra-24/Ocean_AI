import re
from typing import List

from .models import EvalCase, EvalResult


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def judge_case(case: EvalCase, answer: str) -> EvalResult:
    normalized = normalize(answer)
    refusal = any(marker in normalized for marker in ("cannot", "can t", "unable", "not provided", "missing"))
    if case.refusal:
        grounded = 1.0 if refusal else 0.0
        correct = grounded
        refused = grounded
        passed = grounded == 1.0
        failures = [] if passed else ["wrong_refusal"]
        return EvalResult(case.id, case.kind, passed,
                          {"grounded": grounded, "correct": correct, "refused": refused},
                          answer, failures)

    facts = [normalize(fact) for fact in case.key_facts if normalize(fact)]
    if facts:
        matched = sum(1 for fact in facts if all(term in normalized for term in fact.split()[:6]))
        fact_score = matched / len(facts)
    else:
        fact_score = 0.0
    source_score = 1.0 if case.expected_sources and any(
        normalize(case_source) in normalized for case_source in case.expected_sources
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

