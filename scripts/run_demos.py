import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeai.pipeline import run_factory


root = Path(__file__).resolve().parent.parent

run_factory(
    "I need an assistant that answers HR policy questions for shore staff.",
    root / "demo_data" / "hr_docs",
    root / "demo_runs" / "hr",
)

run_factory(
    "I need a ship-spares procurement assistant that finds catalogue items, prices, supplier terms, and calculates order totals.",
    root / "demo_data" / "procurement_docs",
    root / "demo_runs" / "procurement",
)
