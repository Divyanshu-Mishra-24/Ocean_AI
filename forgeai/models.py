from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SourceDocument:
    path: str
    text: str


@dataclass
class Requirements:
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: List[str] = field(default_factory=list)
    must_refuse_topics: List[str] = field(default_factory=list)
    unsupported_requests: List[str] = field(default_factory=list)
    clarifying_questions: List[str] = field(default_factory=list)
    source_documents: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentDefinition:
    name: str
    system_prompt: str
    retrieval: Dict[str, Any]
    tools: List[str] = field(default_factory=list)
    output_contract: Dict[str, Any] = field(default_factory=dict)
    groundability: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvalCase:
    id: str
    kind: str
    question: str
    expected_answer: str
    expected_sources: List[str] = field(default_factory=list)
    key_facts: List[str] = field(default_factory=list)
    refusal: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvalResult:
    case_id: str
    kind: str
    passed: bool
    scores: Dict[str, float]
    answer: str
    failures: List[str] = field(default_factory=list)
    judge_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
