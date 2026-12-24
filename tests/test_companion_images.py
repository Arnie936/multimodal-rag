import unittest
from unittest.mock import MagicMock, patch

from lib import db


class CompanionPdfImagesTests(unittest.TestCase):
    def test_includes_images_from_only_the_matched_source_pages(self):
        returned_images = [
            {
                "id": "page-image",
                "source_file_id": "source-1",
                "page_number": 3,
                "element_type": "pdf_picture",
                "content_type": "pdf",
            },
            {
                "id": "other-page",
                "source_file_id": "source-1",
                "page_number": 4,
                "element_type": "pdf_picture",
            },
            {
                "id": "other-source",
                "source_file_id": "source-2",
                "page_number": 3,
                "element_type": "pdf_picture",
            },
            {
                "id": "already-returned",
                "source_file_id": "source-1",
                "page_number": 3,
                "element_type": "pdf_table_image",
            },
        ]
        query = MagicMock()
        query.in_.return_value = query
        query.execute.return_value.data = returned_images
        client = MagicMock()
        client.table.return_value.select.return_value = query

        results = [
            {
                "id": "text-3",
                "content_type": "pdf",
                "element_type": "pdf_text",
                "source_file_id": "source-1",
                "page_number": 3,
                "similarity": 0.82,
            },
            {
                "id": "already-returned",
                "content_type": "pdf",
                "element_type": "pdf_table_image",
                "source_file_id": "source-1",
                "page_number": 3,
            },
        ]

        with patch("lib.db.get_client", return_value=client):
            companions = db.get_companion_pdf_images(results)

        self.assertEqual([row["id"] for row in companions], ["page-image"])
        self.assertEqual(companions[0]["similarity"], 0.82)
        self.assertEqual(companions[0]["retrieval_method"], "matched_page")

    @patch("lib.db.get_client")
    def test_skips_database_query_when_no_pdf_text_matched(self, get_client):
        self.assertEqual(
            db.get_companion_pdf_images([
                {"content_type": "text", "element_type": None}
            ]),
            [],
        )
        get_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
