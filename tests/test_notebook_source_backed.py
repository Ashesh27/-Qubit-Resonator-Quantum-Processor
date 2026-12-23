import ast
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_notebook(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class NotebookSourceBackedTests(unittest.TestCase):
    def test_nb02_imports_engine_and_passes_config_and_move_table(self):
        nb = load_notebook("02_two_channel_leakage_study.ipynb")
        sources = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertIn('sys.path.insert(0, str(Path.cwd() / "src"))', sources[0])
        self.assertIn("from iqm_star.qec_simulator import (", sources[0])
        self.assertFalse(any("def simulate_mc(" in s or "def _sim_batch(" in s for s in sources))
        calls = []
        for source in sources:
            tree = ast.parse(source)
            calls.extend(
                node for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "simulate_mc"
            )
        self.assertTrue(calls)
        self.assertTrue(all(len(call.args) >= 3 for call in calls))
        self.assertTrue(all(isinstance(call.args[0], ast.Name) and call.args[0].id == "CFG" for call in calls))
        self.assertTrue(all(isinstance(call.args[1], ast.Name) and call.args[1].id == "MOVE_TBL" for call in calls))

    def test_nb06_uses_shared_adapter_and_keeps_analysis_in_notebook(self):
        nb = load_notebook("06_decision_value.ipynb")
        sources = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertIn("simulate_decision_action", sources[0])
        self.assertIn("return simulate_decision_action(", sources[1])
        self.assertIn("for depth in (1, 2, 5, 10)", sources[1])
        self.assertIn("nb06_shared_engine_baseline.csv", sources[1])
        self.assertIn("decision_t21_sensitivity.csv", "\n".join(sources))
        self.assertIn("decision_regret.csv", "\n".join(sources))


if __name__ == "__main__":
    unittest.main()
