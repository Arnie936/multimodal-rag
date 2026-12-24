import unittest
from unittest.mock import MagicMock, patch

from lib import db
from lib.embedding_models import EMBEDDINGGEMMA


class EmbeddingModelRoutingTests(unittest.TestCase):
    def test_insert_routes_gemma_vectors_to_its_own_table(self):
        response = MagicMock()
        response.data = [{"id": "gemma-document"}]
        query = MagicMock()
        query.execute.return_value = response
        client = MagicMock()
        client.table.return_value.upsert.return_value = query

        with patch("lib.db.get_client", return_value=client):
            result = db.insert_document(
                title="sample",
                content_type="text",
                original_filename="sample.txt",
                chunk_index=0,
                chunk_total=1,
                text_content="sample text",
                metadata={},
                embedding=[0.0] * 768,
                embedding_model=EMBEDDINGGEMMA,
            )

        self.assertEqual(result["id"], "gemma-document")
        client.table.assert_called_once_with("documents_gemma")

    def test_insert_rejects_vectors_from_another_embedding_space(self):
        with patch("lib.db.get_client") as get_client:
            with self.assertRaisesRegex(ValueError, "Expected 768 dimensions"):
                db.insert_document(
                    title="sample",
                    content_type="text",
                    original_filename="sample.txt",
                    chunk_index=0,
                    chunk_total=1,
                    text_content="sample text",
                    metadata={},
                    embedding=[0.0] * 3072,
                    embedding_model=EMBEDDINGGEMMA,
                )

        get_client.assert_not_called()

    def test_gemma_search_uses_gemma_rpc(self):
        response = MagicMock()
        response.data = []
        query = MagicMock()
        query.execute.return_value = response
        client = MagicMock()
        client.rpc.return_value = query

        with patch("lib.db.get_client", return_value=client):
            result = db.search_documents(
                query_embedding=[0.0] * 768,
                embedding_model=EMBEDDINGGEMMA,
            )

        self.assertEqual(result, [])
        self.assertEqual(client.rpc.call_args.args[0], "match_documents_gemma")


if __name__ == "__main__":
    unittest.main()
