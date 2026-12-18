import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List

from .factory import (
    deterministic_answer,
    generate_agent,
    generate_eval_cases,
    interview,
)
from .io_utils import load_documents, write_json
from .judge import judge_case
from .models import EvalResult, Requirements, SourceDocument
from .optimizer import classify_and_fix
from .retrieval import chunk_document


def run_factory(
    brief: str,
    documents_folder: Path,
    output_folder: Path,
    answers: Dict[str, str] = None,
    max_iterations: int = 3,
    checkpoint: bool = False,
    token_budget: int = 100000,
) -> Dict:
    documents = load_documents(documents_folder)
    requirements = interview(brief, documents, answers)
    write_json(output_folder / "requirements.json", requirements.to_dict())

    agent = generate_agent(requirements)
    write_json(output_folder / "agent.json", agent.to_dict())

    cases = generate_eval_cases(requirements, documents)
    write_json(output_folder / "eval_set.json", [case.to_dict() for case in cases])
    write_json(output_folder / "generation_prompts.json", {
        "eval_generation_prompt": (
            "Given the source documents and requirements, generate at least 20 unique test cases. "
            "Include answerable questions with exact source paths and key facts, out-of-scope refusal cases, "
            "ambiguous edge cases, and cross-document questions. Never use facts absent from the sources."
        ),
        "answer_generation_prompt": (
            "Answer only from retrieved source passages. Cite source filenames. Refuse unsupported claims "
            "and state ambiguity explicitly."
        ),
    })

    if checkpoint:
        write_json(output_folder / "requirements_for_approval.json", requirements.to_dict())

    chunks = []
    for document in documents:
        chunks.extend(chunk_document(document, agent.retrieval["chunk_size"], agent.retrieval["overlap"]))

    iteration_logs = []
    scorecards = []
    final_results = []
    for iteration in range(max_iterations + 1):
        results: List[EvalResult] = []
        for case in cases:
            answer = deterministic_answer(agent, chunks, case.question)
            results.append(judge_case(case, answer))
        final_results = results
        passed = sum(result.passed for result in results)
        total = len(results)
        scorecard = {
            "iteration": iteration,
            "passed": passed,
            "total": total,
            "score": round(passed / total, 4) if total else 0.0,
            "grounded": round(sum(result.scores["grounded"] for result in results) / total, 4),
            "correct": round(sum(result.scores["correct"] for result in results) / total, 4),
            "refused_correctly": round(sum(result.scores["refused"] for result in results) / total, 4),
        }
        scorecards.append(scorecard)
        if iteration_logs and "score_after" not in iteration_logs[-1]:
            iteration_logs[-1]["score_after"] = scorecard["score"]
        if iteration >= max_iterations:
            iteration_logs.append({
                "iteration": iteration,
                "change": "Stop: maximum iterations reached.",
                "failures_addressed": [],
                "score_before": scorecards[-2]["score"] if len(scorecards) > 1 else scorecard["score"],
                "score_after": scorecard["score"],
            })
            break
        if passed == total:
            iteration_logs.append({
                "iteration": iteration,
                "change": "No change: eval set passed.",
                "failures_addressed": [],
                "score_before": scorecard["score"],
                "score_after": scorecard["score"],
            })
            break
        score_before = scorecard["score"]
        change, addressed = classify_and_fix(agent, results)
        iteration_logs.append({
            "iteration": iteration,
            "change": change,
            "failures_addressed": addressed,
            "score_before": score_before,
        })
        write_json(output_folder / "agent.json", agent.to_dict())
        chunks = []
        for document in documents:
            chunks.extend(chunk_document(document, agent.retrieval["chunk_size"], agent.retrieval["overlap"]))

    write_json(output_folder / "iteration_logs.json", iteration_logs)
    write_json(output_folder / "scorecards.json", scorecards)
    write_json(output_folder / "eval_results.json", [result.to_dict() for result in final_results])

    failing = [result for result in final_results if not result.passed]
    report = {
        "brief": brief,
        "documents": [
            str(path)
            for path in sorted(documents_folder.iterdir())
            if path.is_file() and "synthesis_prompt" not in path.name.lower()
        ],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "final_score": scorecards[-1]["score"],
        "iterations_used": len(scorecards) - 1,
        "passed": len(final_results) - len(failing),
        "total": len(final_results),
        "still_fails": [
            {"case_id": result.case_id, "question": next((c.question for c in cases if c.id == result.case_id), ""),
             "failures": result.failures, "answer": result.answer}
            for result in failing
        ],
        "groundability": requirements.unsupported_requests,
        "budget": {
            "token_budget": token_budget,
            "estimated_tokens": len(cases) * (max_iterations + 1) * 300,
            "budget_exceeded": len(cases) * (max_iterations + 1) * 300 > token_budget,
        },
        "judge_controls": {
            "method": "deterministic source and fact overlap",
            "position_bias": "not applicable: no ranked judge or answer pair",
            "self_preference": "not applicable: judge is not the generator model",
            "verbosity_bias": "answers are scored for fact coverage and source support, not length",
            "known_limitation": "Lexical overlap may miss valid paraphrases; sample scores are evidence, not human authority.",
        },
        "human_checkpoint_requested": checkpoint,
        "limitations": [
            "The default judge is deterministic and checks lexical fact coverage; it is not a human correctness authority.",
            "Generated answers are extracted from local sources rather than produced by a hosted generative model.",
        ],
    }
    write_json(output_folder / "report.json", report)
    write_json(output_folder / "run_manifest.json", {
        "brief": brief,
        "documents_folder": str(documents_folder),
        "output_folder": str(output_folder),
        "artifacts": ["requirements.json", "agent.json", "eval_set.json", "eval_results.json",
                      "generation_prompts.json", "iteration_logs.json", "scorecards.json", "report.json"],
    })
    return report
