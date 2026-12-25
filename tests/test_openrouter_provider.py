from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.agents.nodes import reasoning
from app.agents.nodes import retrieval
from app.agents.nodes import reranking
from app.agents.nodes.safety import is_unasked_clinical_vignette, safety_node
from app.embeddings import embedder
from config.settings import settings


class OpenRouterProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_settings = {
            "llm_provider": settings.llm_provider,
            "openrouter_api_key": settings.openrouter_api_key,
            "openrouter_base_url": settings.openrouter_base_url,
            "openrouter_chat_model": settings.openrouter_chat_model,
            "embedding_provider": settings.embedding_provider,
        }
        self.original_reasoning_client = reasoning._client
        self.original_embedding_client = embedder._client
        settings.llm_provider = "openrouter"
        settings.openrouter_api_key = "test-openrouter-key"
        settings.openrouter_base_url = "https://openrouter.example/api/v1"
        settings.openrouter_chat_model = "openai/gpt-oss-120b"
        settings.embedding_provider = None
        reasoning._client = None
        embedder._client = None

    def tearDown(self) -> None:
        for name, value in self.original_settings.items():
            setattr(settings, name, value)
        reasoning._client = self.original_reasoning_client
        embedder._client = self.original_embedding_client

    def test_openrouter_client_uses_configured_endpoint_and_key(self) -> None:
        with patch.object(reasoning, "OpenAI") as openai:
            reasoning._get_client()

        openai.assert_called_once_with(
            base_url="https://openrouter.example/api/v1",
            api_key="test-openrouter-key",
        )

    def test_chat_completion_uses_configured_gpt_oss_model(self) -> None:
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="grounded answer")
                                )
                            ]
                        )
                    )
                )
            )
        )
        with patch.object(reasoning, "_get_client", return_value=client):
            result = reasoning._call_llm("system", "source context", "question")

        self.assertEqual(result, "grounded answer")
        call = client.chat.completions.create.call_args
        self.assertEqual(call.kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(call.kwargs["temperature"], 0.1)
        self.assertEqual(call.kwargs["max_tokens"], 4000)

    def test_openrouter_chat_keeps_local_ollama_embeddings(self) -> None:
        response = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]
        )
        with patch.object(embedder, "OpenAI") as openai:
            openai.return_value.embeddings.create.return_value = response

            embedder._embed_batch(["rotator cuff"], is_query=True)

        openai.assert_called_once_with(
            base_url=settings.ollama_base_url,
            api_key="ollama",
        )
        openai.return_value.embeddings.create.assert_called_once_with(
            model="nomic-embed-text",
            input=["search_query: rotator cuff"],
        )

    def test_openrouter_requires_api_key(self) -> None:
        settings.openrouter_api_key = ""
        with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY"):
            reasoning._get_client()

    def test_source_quote_must_match_the_cited_chunk(self) -> None:
        chunks = [
            {"text": "The painful arc occurs during overhead reaching in mid-range."},
            {"text": "Active elevation may reach 90 to 130 degrees after rehabilitation."},
        ]
        answer = (
            "### ANSWER\nA painful arc occurs mid-range [Source 2].\n\n"
            "### CLINICAL BREAKDOWN\nNot specified.\n\n"
            "### CLINICAL REASONING\nNot specified.\n\n"
            "### SOURCES\n"
            '- [Source 2] Book, page 2 — "The painful arc occurs during overhead reaching in mid-range."\n'
        )

        self.assertFalse(reasoning._source_references_match_evidence(answer, chunks))

    def test_source_quote_matches_when_cited_chunk_contains_it(self) -> None:
        chunks = [
            {"text": "The painful arc occurs during overhead reaching in mid-range."}
        ]
        answer = (
            "### ANSWER\nA painful arc occurs mid-range [Source 1].\n\n"
            "### CLINICAL BREAKDOWN\nNot specified.\n\n"
            "### CLINICAL REASONING\nNot specified.\n\n"
            "### SOURCES\n"
            '- [Source 1] Book, page 1 — "The painful arc occurs during overhead reaching in mid-range."\n'
        )

        self.assertTrue(reasoning._source_references_match_evidence(answer, chunks))

    def test_case_vignette_prompts_for_evidence_summary_without_diagnosis(self) -> None:
        query = (
            "A 42-year-old male reports shoulder pain while reaching overhead. "
            "Active abduction is painful."
        )
        state = {
            "query": query,
            "reranked_chunks": [
                {"text": "The source describes a painful arc during overhead reaching."}
            ],
            "retrieval_status": "sufficient",
            "is_case_vignette": True,
        }
        answer = (
            "### ANSWER\nThe source describes a painful arc [Source 1].\n\n"
            "### CLINICAL BREAKDOWN\nThe source mentions overhead reaching [Source 1].\n\n"
            "### CLINICAL REASONING\nNo diagnosis is made.\n\n"
            "### SOURCES\n"
            '- [Source 1] Book — "The source describes a painful arc during overhead reaching."\n'
        )
        with patch.object(reasoning, "_call_llm", return_value=answer) as call_llm:
            result = reasoning.reasoning_node(state)

        self.assertTrue(call_llm.call_args.kwargs["case_vignette"])
        self.assertIn("The source describes a painful arc", result["answer"])

    def test_explicit_question_is_not_classified_as_case_only_prompt(self) -> None:
        query = "A 42-year-old male reports shoulder pain. What do the sources say?"
        self.assertFalse(is_unasked_clinical_vignette(query))

    def test_case_search_query_removes_demographics_and_expands_shoulder_terms(self) -> None:
        query = (
            "A 42-year-old male software engineer reports right shoulder pain for "
            "the past three months. The pain increases while reaching overhead, "
            "putting on a shirt, and sleeping on the affected side. Active abduction "
            "is painful between 60° and 120°, while passive ROM is relatively preserved."
        )

        search_query = retrieval._build_case_search_query(query)

        self.assertNotIn("software", search_query)
        self.assertIn("dressing", search_query)
        self.assertIn("affected side", search_query)
        self.assertIn("abduction", search_query)
        self.assertIn("passive range of motion", search_query)
        self.assertIn("painful arc", search_query)

    def test_normalized_case_query_is_used_for_retrieval_and_reranking(self) -> None:
        query = "A 42-year-old patient reports shoulder pain with overhead reaching."
        normalized = retrieval._build_case_search_query(query)
        candidate = {"text": "Relevant retrieved evidence.", "metadata": {}}
        with patch.object(
            retrieval, "hybrid_search", return_value=[candidate]
        ) as hybrid_search:
            state = retrieval.retrieval_node(
                {"query": query, "is_case_vignette": True}
            )

        hybrid_search.assert_called_once_with(
            normalized,
            top_k=retrieval.settings.retrieval_top_k,
        )
        self.assertEqual(state["retrieval_query"], normalized)

        with patch.object(
            reranking,
            "rerank",
            return_value=[{**candidate, "rerank_score": 1.0}],
        ) as rerank:
            reranking.reranking_node(state)

        self.assertEqual(rerank.call_args.args[0], normalized)

    def test_safety_node_marks_vignette_without_blocking_it(self) -> None:
        state = safety_node(
            {"query": "A 42-year-old male reports shoulder pain and limited abduction."}
        )
        self.assertTrue(state["is_safe"])
        self.assertTrue(state["is_case_vignette"])


if __name__ == "__main__":
    unittest.main()
