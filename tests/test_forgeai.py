import tempfile
import unittest
from pathlib import Path

from forgeai.factory import choose_tools, generate_agent, interview
from forgeai.io_utils import load_documents
from forgeai.pipeline import run_factory
from forgeai.runner import AgentRunner
from forgeai.io_utils import extract_pdf


class ForgeAITests(unittest.TestCase):
    def test_tool_selection_is_brief_specific(self):
        self.assertEqual(choose_tools("Answer HR leave policy questions"), [])
        self.assertIn("csv_lookup", choose_tools("Find items in the catalogue"))
        self.assertIn("calculator", choose_tools("Calculate the total order cost"))
        self.assertNotIn("public_http", choose_tools("Answer HR leave policy questions"))

    def test_hr_demo_build_and_chat(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            report = run_factory(
                "I need an assistant that answers HR policy questions for shore staff.",
                root / "demo_data" / "hr_docs",
                output,
            )
            runner = AgentRunner(output / "agent.json", root / "demo_data" / "hr_docs")
            answer = runner.chat("How many days of annual leave do employees receive?")
            self.assertIn("20", answer)
            self.assertGreaterEqual(report["total"], 20)
            self.assertIn("status", (output / "agent.json").read_text())

    def test_pdf_extraction_and_assignment_run(self):
        root = Path(__file__).resolve().parent.parent
        text = extract_pdf(root / "OceanAI_Jr_GenAI_Engineer_Campus_Recruitment_Assignment.pdf")
        self.assertIn("ForgeAI", text)
        with tempfile.TemporaryDirectory() as tmp:
            report = run_factory(
                "Answer questions about the ForgeAI assignment.",
                root,
                Path(tmp),
            )
            self.assertGreaterEqual(report["total"], 20)


if __name__ == "__main__":
    unittest.main()
