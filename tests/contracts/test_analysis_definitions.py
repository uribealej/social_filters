"""The shared analysis definitions and their document must agree."""

import inspect
import re
import unittest
from pathlib import Path

from src import analysis_definitions as definitions
from src.active_neuron_analysis import build_active_neuron_matrices_all_fish
from src.several_fish_diagnostics import SPARSENESS_RESPONSE_METHODS

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs" / "analysis_definitions.md"
GROUPS = ("ACTIVE_NEURON", "SELECTIVE_NEURON", "SHARED_NEURON", "COHORT_INCLUSION", "FISH_LEVEL_DECISION",
          "SIGNIFICANCE_DETECTION")
ROW = re.compile(r"^\| `(?P<group>[A-Z_]+)\.(?P<key>\w+)` \| (?P<value>[^|]+?) \|", re.MULTILINE)


def _documented_values():
    """Return {(group, key): value text} from the document's Values table."""
    return {(match["group"], match["key"]): match["value"].strip() for match in ROW.finditer(DOCUMENT.read_text(encoding="utf-8"))}


class AnalysisDefinitionsDocumentTests(unittest.TestCase):
    def test_document_lists_every_value_once_and_equal(self):
        documented = _documented_values()
        defined = {(group, key): value for group in GROUPS for key, value in getattr(definitions, group).items()}
        self.assertEqual(set(documented), set(defined), "Values table and src/analysis_definitions.py list different keys.")
        for (group, key), value in defined.items():
            with self.subTest(key=f"{group}.{key}"):
                text = documented[(group, key)]
                if isinstance(value, bool) or value is None or isinstance(value, str):
                    self.assertEqual(text, str(value))
                else:
                    self.assertAlmostEqual(float(text), float(value))

    def test_active_definition_matches_the_helper(self):
        parameters = inspect.signature(build_active_neuron_matrices_all_fish).parameters
        self.assertFalse(set(definitions.ACTIVE_NEURON) - set(parameters))

    def test_sparseness_method_is_known(self):
        self.assertIn(definitions.SELECTIVE_NEURON["sparseness_method"], SPARSENESS_RESPONSE_METHODS)


if __name__ == "__main__":
    unittest.main()
