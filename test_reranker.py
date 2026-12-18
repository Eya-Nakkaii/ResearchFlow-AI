
import unittest

from reranker import rerank


class TestReranker(unittest.TestCase):

    def test_empty_matches_returns_empty(self):
        self.assertEqual(rerank("peu importe", [], top_k=5), [])

    def test_reorders_by_actual_relevance_not_input_order(self):
        # The two distractor passages share surface words with the question
        # (machine, maintenance) without answering it, while the correct
        # passage is placed last in the input list. A naive "keep input
        # order" implementation would fail this; a real cross-encoder
        # should still rank the relevant passage first.
        question = "Quel est le taux de disponibilite de la machine M10 ?"
        matches = [
            {"source": "a.txt", "page": 0, "chunk_number": 0,
             "content": "La maintenance preventive des machines est planifiee chaque trimestre.",
             "distance": 0.1},
            {"source": "b.txt", "page": 0, "chunk_number": 0,
             "content": "La machine M22 fait l'objet d'un controle qualite mensuel.",
             "distance": 0.2},
            {"source": "c.txt", "page": 0, "chunk_number": 0,
             "content": "Le taux de disponibilite de la machine M10 est de 92 pourcent.",
             "distance": 0.3},
        ]

        reranked = rerank(question, matches, top_k=3)

        self.assertEqual(reranked[0]["source"], "c.txt")
        self.assertIn("rerank_score", reranked[0])

    def test_top_k_truncates_the_pool(self):
        question = "Question de test"
        matches = [
            {"source": f"doc{i}.txt", "page": 0, "chunk_number": 0,
             "content": f"Contenu numero {i}", "distance": 0.1 * i}
            for i in range(5)
        ]
        reranked = rerank(question, matches, top_k=2)
        self.assertEqual(len(reranked), 2)


if __name__ == "__main__":
    unittest.main()
