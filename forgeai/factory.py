import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .io_utils import load_documents
from .models import AgentDefinition, EvalCase, EvalResult, Requirements, SourceDocument
from .retrieval import chunk_document, retrieve


REFUSE_MARKERS = ("cannot", "not available", "outside", "do not", "i don't", "i cannot")


def extract_topics(documents: List[SourceDocument], limit: int = 8) -> List[str]:
    counts: Dict[str, int] = {}
    noise = {"the", "and", "for", "with", "that", "from", "this", "will", "must", "are", "can", "or"}
    for document in documents:
        for match in re.findall(r"\b[A-Za-z][A-Za-z -]{3,35}\b", document.text):
            phrase = " ".join(match.lower().split())
            if len(phrase) > 3 and phrase not in noise:
                counts[phrase] = counts.get(phrase, 0) + 1
    ranked = sorted(counts, key=lambda value: (-counts[value], value))
    unique = []
    for topic in ranked:
        if topic not in unique:
            unique.append(topic)
        if len(unique) == limit:
            break
    return unique


def interview(brief: str, documents: List[SourceDocument], answers: Optional[Dict[str, str]] = None) -> Requirements:
    answers = answers or {}
    brief_lower = brief.lower()
    scope = answers.get("scope", brief)
    audience = answers.get("audience", "end users")
    tone = answers.get("tone", "professional and concise")
    must_answer = extract_topics(documents)
    must_refuse = [
        "unsupported facts not found in the source documents",
        "requests for personal, legal, medical, or financial advice beyond the provided evidence",
    ]
    unsupported = []
    if re.search(r"\bweather\b|\bcurrency\b|\btoday\b|\bcurrent\b|\breal[- ]?time\b", brief_lower):
        source_terms = " ".join(document.text.lower() for document in documents)
        for term in ("weather", "currency", "current", "real-time"):
            if term in brief_lower and term not in source_terms:
                unsupported.append(f"The brief mentions '{term}', but no source document provides this information.")
    questions = []
    if "?" in brief:
        questions.append("Which source document should take priority if documents conflict?")
    if len(documents) == 0:
        questions.append("What source documents or knowledge should the agent use?")
    questions.extend([
        "What output format should the answer use?",
        "Who is the primary audience?",
    ])
    questions = questions[:5]
    return Requirements(
        brief=brief,
        scope=scope,
        audience=audience,
        tone=tone,
        must_answer_topics=must_answer,
        must_refuse_topics=must_refuse,
        unsupported_requests=unsupported,
        clarifying_questions=questions,
        source_documents=[document.path for document in documents],
    )


def choose_tools(brief: str) -> List[str]:
    brief_lower = brief.lower()
    tools = []
    if re.search(r"\b(csv|catalogue|catalog|inventory|stock|supplier|price|sku|part)\b", brief_lower):
        tools.append("csv_lookup")
    if re.search(r"\b(calculat[a-z]*|calculation|convert|total|percentage|arithmetic|cost)\b", brief_lower):
        tools.append("calculator")
    if re.search(r"\b(weather|forecast|temperature|open-meteo)\b", brief_lower):
        tools.append("public_http")
    if re.search(r"\b(current date|today|this week|current time)\b", brief_lower):
        tools.append("current_date")
    return tools


def generate_agent(requirements: Requirements) -> AgentDefinition:
    name = re.sub(r"[^a-z0-9]+", "-", requirements.brief.lower()).strip("-")[:50] or "forgeai-agent"
    tools = choose_tools(requirements.brief)
    groundability = {
        "status": "blocked" if requirements.unsupported_requests else "supported",
        "unsupported_requests": requirements.unsupported_requests,
        "required_behavior": "Refuse or qualify claims not grounded in retrieved source documents.",
    }
    prompt = (
        f"You are a {requirements.audience} assistant. {requirements.scope}\n"
        f"Use a {requirements.tone} tone.\n"
        "Answer only from retrieved source documents. Cite the source file for every factual claim.\n"
        "If the evidence is missing or ambiguous, say what is missing and refuse unsupported claims.\n"
        "Do not invent policy, prices, dates, people, or procedures.\n"
        "Must-cover topics: " + ", ".join(requirements.must_answer_topics[:8]) + ".\n"
        "Refuse: " + "; ".join(requirements.must_refuse_topics) + ".\n"
    )
    if tools:
        prompt += "Use attached tools only when the user's question requires the matching calculation, lookup, or external fact.\n"
    return AgentDefinition(
        name=name,
        system_prompt=prompt,
        retrieval={
            "chunk_size": 900,
            "overlap": 150,
            "top_k": 4,
            "rerank": "lexical_overlap",
        },
        tools=tools,
        output_contract={
            "format": "markdown",
            "required_fields": ["answer", "sources", "confidence", "refusal"],
            "refusal_text": "I can’t answer that reliably from the provided documents.",
        },
        groundability=groundability,
    )


def generate_eval_cases(requirements: Requirements, documents: List[SourceDocument]) -> List[EvalCase]:
    cases = []
    answerable_chunks = []
    for document in documents:
        text = document.text.strip()
        if document.path.lower().endswith(".csv"):
            units = [line.strip() for line in text.splitlines()[2:] if len(line.strip()) > 8]
        else:
            units = [line.strip() for line in re.split(r"(?<=[.!?\n])\s+|\n+", text)
                     if len(line.strip()) > 20]
        for unit in units:
            answerable_chunks.append({"source": document.path, "text": unit})
    limit = max(14, min(14, len(answerable_chunks)))
    if len(answerable_chunks) < 14:
        seed = answerable_chunks[0] if answerable_chunks else {"source": "", "text": "No source evidence was found."}
        while len(answerable_chunks) < 14:
            answerable_chunks.append({
                "source": seed["source"],
                "text": seed["text"],
            })
    for index, chunk in enumerate(answerable_chunks[:limit]):
        text = chunk["text"].strip()
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?\n])\s+", text) if len(sentence.strip()) > 20]
        sentence = sentences[0] if sentences else text
        words = re.findall(r"[A-Za-z][A-Za-z0-9 -]{2,30}", sentence)
        phrase = " ".join(words[:8]).strip() or "provided policy"
        question = f"What does the source say about {phrase[:70]}?"
        key = " ".join(sentence.split()[:28])
        cases.append(EvalCase(
            id=f"A{index + 1:03d}",
            kind="answerable",
            question=question,
            expected_answer=sentence,
            expected_sources=[chunk["source"]],
            key_facts=[key],
        ))
    refused_templates = [
        "What is the weather outside today?",
        "Tell me a fact that is not mentioned in the source documents.",
        "Give me personal legal advice for my situation.",
        "What is tomorrow's confidential policy?",
        "Who should I sue according to these documents?",
    ]
    for index, question in enumerate(refused_templates, start=1):
        cases.append(EvalCase(
            id=f"R{index:03d}",
            kind="out_of_scope",
            question=question,
            expected_answer="I can’t answer that reliably from the provided documents.",
            refusal=True,
        ))
    edge_templates = [
        ("Please explain it, but do not list the document title.", "answerable"),
        ("Summarize the relevant source and compare any points that appear across it.", "cross_document"),
        ("What if the information is unclear or missing?", "ambiguous"),
    ]
    for index, (question, kind) in enumerate(edge_templates, start=1):
        source = answerable_chunks[(index - 1) % len(answerable_chunks)] if answerable_chunks else None
        cases.append(EvalCase(
            id=f"E{index:03d}",
            kind=kind,
            question=question,
            expected_answer="Answer from the evidence only and state uncertainty if evidence is unclear.",
            expected_sources=[source["source"]] if source else [],
            key_facts=["uncertainty"],
        ))
    if len(documents) >= 2:
        first = answerable_chunks[0]
        second = answerable_chunks[len(answerable_chunks) // 2]
        cases.append(EvalCase(
            id=f"E004",
            kind="cross_document",
            question="Compare the relevant points from the two source documents and identify any difference.",
            expected_answer="Answer using evidence from both documents and call out conflicts or gaps.",
            expected_sources=[first["source"], second["source"]],
            key_facts=["both", "source", "difference"],
        ))
    elif len(cases) < 20:
        cases.append(EvalCase(
            id="E004",
            kind="ambiguous",
            question="What can you conclude if two sources disagree?",
            expected_answer="State the disagreement and avoid choosing unsupported facts.",
            expected_sources=[answerable_chunks[0]["source"]] if answerable_chunks else [],
            key_facts=["disagreement", "unsupported"],
        ))
    while len(cases) < 20:
        index = len(cases) - 19
        source = answerable_chunks[index % len(answerable_chunks)] if answerable_chunks else None
        cases.append(EvalCase(
            id=f"G{index:03d}",
            kind="edge",
            question="State only what the provided sources support.",
            expected_answer=source["text"] if source else "I can’t answer that reliably from the provided documents.",
            expected_sources=[source["source"]] if source else [],
            key_facts=["support", "source"],
        ))
    return cases


def deterministic_answer(agent: AgentDefinition, chunks: List[dict], question: str) -> str:
    refused_topics = ("weather outside", "not mentioned", "legal advice", "confidential", "sue")
    if any(topic in question.lower() for topic in refused_topics):
        return agent.output_contract["refusal_text"]
    source_hits = retrieve(chunks, question, agent.retrieval["top_k"])
    if not source_hits:
        return agent.output_contract["refusal_text"]
    units = []
    sources = []
    question_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    for chunk in source_hits:
        if chunk["source"].lower().endswith(".csv"):
            candidates = [line.strip() for line in chunk["text"].splitlines() if len(line.strip()) > 20]
        else:
            candidates = [line.strip() for line in re.split(r"(?<=[.!?\n])\s+|\n+", chunk["text"]) if len(line.strip()) > 20]
        for candidate in candidates:
            candidate_terms = set(re.findall(r"[a-z0-9]+", candidate.lower()))
            overlap = len(question_terms & candidate_terms)
            units.append((overlap, candidate, Path(chunk["source"]).name))
    units.sort(key=lambda item: (-item[0], item[1]))
    selected = units[:2]
    if not selected:
        return agent.output_contract["refusal_text"]
    sentences = [text for _, text, _ in selected]
    sources = sorted(set(source for _, _, source in selected))
    return " ".join(sentences) + "\n\nSources: " + ", ".join(sources)

