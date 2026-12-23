import ast
import json
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "06_decision_value.ipynb"


def code_sources():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]


class Notebook06DataDecayTests(unittest.TestCase):
    def test_notebook_imports_the_shared_decision_adapter_and_move_table(self):
        sources = code_sources()
        self.assertIn("sys.path.insert(0, str(Path.cwd() / \"src\"))", sources[0])
        self.assertIn("simulate_decision_action", sources[0])
        self.assertIn('MOVE_TBL = cache["move_nom"]', sources[0])
        self.assertIn("return simulate_decision_action(", sources[1])
        self.assertIn("data_t21_factor=data_t21_factor", sources[1])

    def test_t21_sensitivity_sweep_covers_factors_and_decision_cases(self):
        source = "\n".join(code_sources())
        self.assertIn("T21_FACTORS = (0.0, 1.0, 2.0, 4.0)", source)
        self.assertIn('for hypothesis_name in ("H_mix", "H_bg")', source)
        self.assertIn('for action_name in ("none", "anc+data")', source)
        self.assertIn("decision_t21_sensitivity.csv", source)

    def test_cycle_zero_projection_remains_in_source_backed_engine(self):
        source = (ROOT / "src" / "iqm_star" / "qec_simulator.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        sim_batch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sim_batch")
        segment = ast.get_source_segment(source, sim_batch)
        self.assertIn("proj_x = rng.integers(0, 2, shots", segment)
        self.assertIn("true_sx = ex[:, AX_IDX] ^ proj_x", segment)
        self.assertIn("proj_x[:] = 0", segment)
        self.assertIn("ex[c_ax, AX_IDX] = true_sx[c_ax]", segment)

    def test_t21_is_applied_at_all_five_data_idle_windows(self):
        source = (ROOT / "src" / "iqm_star" / "qec_simulator.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        sim_batch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sim_batch")
        calls = [
            node for node in ast.walk(sim_batch)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_apply_q_t1_th"
            and any(k.arg == "q2_factor" for k in node.keywords)
        ]
        self.assertEqual(len(calls), 5)

    def test_eta10_standard_error_matches_direct_bernoulli_survival(self):
        source = "\n".join(code_sources())
        tree = ast.parse(source)
        helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "eta10_standard_error")
        namespace = {"math": math}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
        eta, shots = 0.01057, 1_000_000
        expected = math.sqrt(eta * (1.0 - eta) / shots)
        self.assertAlmostEqual(namespace["eta10_standard_error"](eta, shots), expected, places=14)


if __name__ == "__main__":
    unittest.main()
