from collections import Counter
from typing import Dict, List, Tuple

from .models import AgentDefinition, EvalResult


def classify_and_fix(agent: AgentDefinition, results: List[EvalResult]) -> Tuple[str, List[str]]:
    counts = Counter(
        failure
        for result in results
        for failure in result.failures
    )
    if not counts:
        return "No change: all cases passed.", []
    addressed = []
    changes = []
    if counts["retrieval_miss"]:
        agent.retrieval["top_k"] = min(8, agent.retrieval["top_k"] + 1)
        agent.retrieval["chunk_size"] = min(1800, agent.retrieval["chunk_size"] + 150)
        addressed.append("retrieval_miss")
        changes.append("Increase retrieval top_k and chunk_size")
    if counts["prompt_defect"]:
        agent.system_prompt += "\nRestate the source evidence in your own words, preserve numeric facts exactly, and cite every source used.\n"
        addressed.append("prompt_defect")
        changes.append("Strengthen factual-preservation prompt instructions")
    if counts["hallucination"]:
        agent.system_prompt += "\nBefore answering, verify every factual claim appears in retrieved text. If it does not, refuse.\n"
        addressed.append("hallucination")
        changes.append("Add a claim-grounding verification instruction")
    if counts["wrong_refusal"]:
        agent.system_prompt += "\nRefuse only unsupported or explicitly out-of-scope requests; answer clearly when source evidence is available.\n"
        addressed.append("wrong_refusal")
        changes.append("Clarify when refusal is required")
    return "; ".join(changes) + ".", addressed
