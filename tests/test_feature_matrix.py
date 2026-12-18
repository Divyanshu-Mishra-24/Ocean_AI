import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document

from forgeai.cli import main
from forgeai.factory import choose_tools, generate_agent, generate_eval_cases, interview
from forgeai.io_utils import load_documents
from forgeai.judge import judge_case
from forgeai.models import EvalCase, EvalResult, SourceDocument
from forgeai.optimizer import classify_and_fix
from forgeai.pipeline import run_factory
from forgeai.runner import AgentRunner
from forgeai.tool_registry import calculator, csv_lookup, current_date, public_http


ROOT = Path(__file__).resolve().parent.parent


class FeatureMatrixTests(unittest.TestCase):
    def test_intake_questions_audience_scope_tone_and_groundability(self):
        docs = [SourceDocument("policy.txt", "Annual leave is 20 days per year.")]
        brief = "I need current weather and HR policy support. What is covered?"
        requirements = interview(brief, docs, {"scope": "HR policy only", "audience": "shore staff", "tone": "plain"})
        self.assertEqual(requirements.scope, "HR policy only")
        self.assertEqual(requirements.audience, "shore staff")
        self.assertEqual(requirements.tone, "plain")
        self.assertLessEqual(len(requirements.clarifying_questions), 5)
        self.assertTrue(requirements.unsupported_requests)
        definition = generate_agent(requirements)
        self.assertEqual(definition.groundability["status"], "blocked")

    def test_tool_registry_selection_and_tool_execution(self):
        self.assertEqual(choose_tools("Answer HR leave questions"), [])
        self.assertEqual(choose_tools("Catalogue lookup and calculate total cost"),
                         ["csv_lookup", "calculator"])
        self.assertIn("public_http", choose_tools("Show the weather forecast"))
        self.assertIn("current_date", choose_tools("What is the current date?"))
        self.assertEqual(calculator("(12 + 3) * 2"), "30")
        with self.assertRaises(ValueError):
            calculator("__import__('os').system('whoami')")
        self.assertEqual(csv_lookup("SKU,Part\nA-1,Pump\nB-2,Valve", "pump"), "a-1,pump")
        self.assertRegex(current_date(), r"^\d{4}-\d{2}-\d{2}$")
        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b'{"ok": true}'
        with patch("forgeai.tool_registry.urlopen", return_value=FakeResponse()):
            self.assertEqual(public_http("https://example.invalid"), '{"ok": true}')

    def test_all_document_formats_load(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "notes.txt").write_text("Text policy evidence.", encoding="utf-8")
            (folder / "notes.md").write_text("# Markdown evidence", encoding="utf-8")
            (folder / "rows.csv").write_text("name,value\npump,4\n", encoding="utf-8")
            (folder / "data.json").write_text('{"value": "JSON evidence"}', encoding="utf-8")
            doc = Document()
            doc.add_paragraph("DOCX evidence is readable.")
            doc.save(folder / "terms.docx")
            documents = load_documents(folder)
            self.assertEqual(len(documents), 5)
            combined = " ".join(document.text for document in documents)
            self.assertIn("Text policy evidence.", combined)
            self.assertIn("name: pump, value: 4", combined)
            self.assertIn("DOCX evidence is readable.", combined)

    def test_eval_generation_and_judge_for_each_case_class(self):
        docs = [
            SourceDocument("leave.txt", "Employees receive 20 paid leave days each year."),
            SourceDocument("remote.txt", "Remote work is approved for two days weekly."),
        ]
        requirements = interview("HR policy agent", docs)
        cases = generate_eval_cases(requirements, docs)
        self.assertGreaterEqual(len(cases), 20)
        self.assertEqual(len(cases), len({case.question for case in cases}))
        kinds = {case.kind for case in cases}
        self.assertIn("answerable", kinds)
        self.assertIn("out_of_scope", kinds)
        self.assertIn("cross_document", kinds)
        answerable = next(case for case in cases if case.kind == "answerable")
        good = judge_case(answerable, answerable.expected_answer + "\nSources: " + Path(answerable.expected_sources[0]).name)
        self.assertTrue(good.passed)
        refused_case = next(case for case in cases if case.refusal)
        self.assertTrue(judge_case(refused_case, "I cannot answer from the provided documents.").passed)
        self.assertFalse(judge_case(refused_case, "Here is an unsupported answer.").passed)

    def test_optimizer_classifies_and_changes_configuration(self):
        agent = generate_agent(interview("HR assistant", [SourceDocument("a.txt", "Leave is 20 days.")]))
        initial_top_k = agent.retrieval["top_k"]
        results = [
            EvalResult("1", "answerable", False, {}, "", ["retrieval_miss"]),
            EvalResult("2", "answerable", False, {}, "", ["hallucination"]),
            EvalResult("3", "answerable", False, {}, "", ["prompt_defect"]),
            EvalResult("4", "out_of_scope", False, {}, "", ["wrong_refusal"]),
        ]
        change, addressed = classify_and_fix(agent, results)
        self.assertEqual(set(addressed), {"retrieval_miss", "hallucination", "prompt_defect", "wrong_refusal"})
        self.assertEqual(agent.retrieval["top_k"], initial_top_k + 1)
        self.assertIn("verify every factual claim", agent.system_prompt)
        self.assertIn("factual-preservation", change)

    def test_pipeline_artifacts_iteration_limit_report_and_chat(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            report = run_factory(
                "I need an assistant that answers HR policy questions.",
                ROOT / "demo_data" / "hr_docs",
                output,
                checkpoint=True,
                token_budget=1,
            )
            expected = {
                "requirements.json", "agent.json", "eval_set.json", "eval_results.json",
                "generation_prompts.json", "iteration_logs.json", "scorecards.json",
                "report.json", "run_manifest.json", "requirements_for_approval.json",
            }
            self.assertLessEqual(report["iterations_used"], 3)
            self.assertTrue(expected.issubset({path.name for path in output.iterdir()}))
            self.assertGreaterEqual(report["total"], 20)
            self.assertTrue(report["budget"]["budget_exceeded"])
            scorecards = json.loads((output / "scorecards.json").read_text(encoding="utf-8"))
            logs = json.loads((output / "iteration_logs.json").read_text(encoding="utf-8"))
            self.assertLessEqual(len(scorecards), 4)
            self.assertTrue(all("score_before" in item and "score_after" in item for item in logs))
            self.assertIn("verbosity_bias", report["judge_controls"])
            runner = AgentRunner(output / "agent.json", ROOT / "demo_data" / "hr_docs")
            self.assertIn("20", runner.chat("How many paid annual leave days are provided?"))
            self.assertTrue(runner.chat("What is the weather outside today?").startswith("I can’t"))

    def test_cli_interviewer_writes_run(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "cli-run"
            args = [
                "forge.py", "build", "Answer HR questions",
                str(ROOT / "demo_data" / "hr_docs"), "--output", str(output), "--interactive",
            ]
            with patch("sys.argv", args), patch("builtins.input", side_effect=["", "shore staff", "concise"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    main()
            requirements = json.loads((output / "requirements.json").read_text(encoding="utf-8"))
            self.assertEqual(requirements["audience"], "shore staff")

    def test_pdf_extraction_fixture(self):
        docs = load_documents(ROOT)
        assignment = next(document for document in docs if document.path.lower().endswith(".pdf"))
        self.assertIn("The Agent That Builds Agents", assignment.text)


if __name__ == "__main__":
    unittest.main()
