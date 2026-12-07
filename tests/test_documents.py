import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from lib import db


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.table = MagicMock()
        client = MagicMock()
        client.table.return_value = self.table
        patcher = patch.object(db, "get_client", return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_import_interleaved_files_and_duplicate_rows(self):
        first = {"original_filename": "notes", "chunk_index": 0}
        other = dict(first, collection="other")
        export = dict(first, id="old", created_at="then", fts="generated")
        rows = [export, other, dict(first, collection="default"), dict(other, chunk_index=1)]
        with patch.object(db, "get_existing_chunks", side_effect=[set(), {1}]) as lookup:
            self.assertEqual(db.import_documents(rows), 2)
            self.assertEqual(lookup.call_args_list, [call("notes", "default"), call("notes", "other")])
        self.assertEqual(self.table.insert.call_args_list, [call(first), call(other)])
        self.assertEqual(export["id"], "old")

    def test_resume_beyond_server_page_limit(self):
        query = self.table.select.return_value
        query.eq.return_value = query.order.return_value = query.range.return_value = query
        query.execute.side_effect = [
            SimpleNamespace(data=[{"chunk_index": 0}, {"chunk_index": 2}], count=3),
            SimpleNamespace(data=[{"chunk_index": 3}], count=3),
        ]
        self.assertEqual(db.get_existing_chunks("notes", "work"), {0, 2, 3})
        query.eq.assert_has_calls([call("original_filename", "notes"), call("collection", "work")])
        self.assertEqual([c.args[0] for c in query.range.call_args_list], [0, 2])

    def test_delete_filters_by_collection_and_filename(self):
        query = self.table.delete.return_value
        query.eq.return_value = query
        query.execute.return_value.data = [{}]
        self.assertEqual(db.delete_by_filename("notes", "work"), 1)
        self.assertEqual(query.eq.call_args_list, [call("original_filename", "notes"), call("collection", "work")])
