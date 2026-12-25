from __future__ import annotations

import asyncio
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app.api import kb_admin_routes, query_routes
from app.models.request import QueryRequest


class RenderReadinessTests(unittest.TestCase):
    def test_query_does_not_log_question_text(self) -> None:
        question = "Patient-specific detail that must not appear in logs."

        class MissingFile:
            def is_file(self) -> bool:
                return False

        async def run_query() -> None:
            with (
                patch.object(query_routes.settings, "faiss_index_path", MissingFile()),
                patch.object(query_routes.settings, "docstore_path", MissingFile()),
                patch.object(query_routes.settings, "manifest_path", MissingFile()),
            ):
                with self.assertLogs(query_routes.logger, level="INFO") as captured:
                    with self.assertRaises(HTTPException):
                        await query_routes.query_endpoint(QueryRequest(question=question))
            self.assertNotIn(question, "\n".join(captured.output))

        asyncio.run(run_query())

    def test_query_returns_503_when_private_index_is_missing(self) -> None:
        class MissingFile:
            def is_file(self) -> bool:
                return False

        async def run_query() -> None:
            with (
                patch.object(query_routes.settings, "faiss_index_path", MissingFile()),
                patch.object(query_routes.settings, "docstore_path", MissingFile()),
                patch.object(query_routes.settings, "manifest_path", MissingFile()),
            ):
                with self.assertRaises(HTTPException) as error:
                    await query_routes.query_endpoint(
                        QueryRequest(question="What evidence supports knee rehabilitation?")
                    )
            self.assertEqual(error.exception.status_code, 503)

        asyncio.run(run_query())

    def test_index_upload_rejects_unexpected_archive_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "invalid.zip"
            staging = root / "staging"
            staging.mkdir()
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../index.faiss", b"")
                archive.writestr("docstore.json", b"{}")
                archive.writestr("manifest.json", b"{}")

            with self.assertRaises(HTTPException) as error:
                kb_admin_routes._extract_archive(archive_path, staging)

        self.assertEqual(error.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
