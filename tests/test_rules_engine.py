import random
import unittest

from rules_engine import Fact, Rule, RuleEngine, Condition, excel_export_questions
from rules_engine.packs import EXCEL_QUESTIONS


class RulesEngineTests(unittest.TestCase):
    def test_excel_fixture_has_exact_question_set(self):
        engine = RuleEngine(excel_export_questions())
        engine.add("request", {"topic": "excel-export"})
        self.assertEqual(engine.questions(), EXCEL_QUESTIONS)

    def test_trace_points_to_rule_and_parent_fact(self):
        engine = RuleEngine([Rule("r", (Condition("request", {"topic": "x"}),), (("question", {"text": "Why?"}),))])
        parent = engine.add("request", {"topic": "x"})
        derived = engine.facts("question", include_inputs=False)[0]
        trace = engine.trace(derived)
        self.assertEqual(trace.rule, "r")
        self.assertEqual(trace.parents, (parent,))

    def test_random_retraction_equals_fresh_recompute(self):
        rules = [
            Rule("a-to-b", (Condition("a", {"id": "$id"}),), (("b", {"id": "$id"}),)),
            Rule("b-to-c", (Condition("b", {"id": "$id"}),), (("c", {"id": "$id"}),)),
            Rule("c-to-d", (Condition("c", {"id": "$id"}),), (("d", {"id": "$id"}),)),
        ]
        rng = random.Random(42)
        engine = RuleEngine(rules); active = set()
        universe = [Fact("a", {"id": i}) for i in range(20)]
        for _ in range(150):
            fact = rng.choice(universe)
            if fact in active:
                engine.retract(fact); active.remove(fact)
            else:
                engine.add(fact); active.add(fact)
            fresh = RuleEngine(rules)
            for item in active: fresh.add(item)
            self.assertEqual(engine.facts(), fresh.facts())


if __name__ == "__main__":
    unittest.main()
