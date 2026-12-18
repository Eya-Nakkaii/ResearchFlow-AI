
import unittest

from graph_hybrid import (
    asks_about_document,
    asks_about_external_information,
    needs_planning,
    router_node,
)


class TestDocumentHeuristic(unittest.TestCase):

    def test_generic_document_phrasing_is_detected(self):
        self.assertTrue(asks_about_document("Que dit mon rapport sur les ventes ?"))
        self.assertTrue(asks_about_document("Resume ce document stp."))

    def test_unrelated_question_is_not_flagged(self):
        self.assertFalse(asks_about_document("Quelle est la capitale de la France ?"))

    def test_does_not_hardcode_specific_filenames(self):
        # Regression test: asks_about_document used to only match a fixed
        # list of the author's own test documents (atlas-30, m05, m18...),
        # so it never generalized to any newly uploaded file. A question
        # naming an arbitrary uploaded document must not rely on that list.
        self.assertFalse(asks_about_document("Que dit rapport_production_2026.pdf ?"))


class TestExternalInfoHeuristic(unittest.TestCase):

    def test_recent_trend_question_is_external(self):
        self.assertTrue(asks_about_external_information("Quelles sont les tendances recentes ?"))

    def test_plain_factual_question_is_not_external(self):
        self.assertFalse(asks_about_external_information("Combien de machines sont citees ?"))


class TestPlanningHeuristic(unittest.TestCase):

    def test_comparison_question_needs_planning(self):
        self.assertTrue(needs_planning("Compare les deux approches en detail."))

    def test_simple_question_skips_planning(self):
        self.assertFalse(needs_planning("Quel est le total ?"))


def make_state(requested_mode="auto", question="", selected_source=None):
    return {
        "question": question,
        "requested_mode": requested_mode,
        "selected_source": selected_source,
    }


class TestRouterNode(unittest.TestCase):

    def test_selected_source_routes_to_document_even_without_keywords(self):
        # A document is selected in the UI dropdown; the question itself
        # does not need to name any file for document mode to apply.
        state = make_state(question="Quel est le total ?", selected_source="rapport_x.pdf")
        result = router_node(state)
        self.assertEqual(result["mode"], "document")

    def test_web_mode_blocked_when_question_targets_local_document(self):
        state = make_state(requested_mode="web", question="Que dit mon rapport ?")
        result = router_node(state)
        self.assertEqual(result["mode"], "blocked")

    def test_unknown_mode_raises(self):
        state = make_state(requested_mode="invalide")
        with self.assertRaises(ValueError):
            router_node(state)


if __name__ == "__main__":
    unittest.main()
