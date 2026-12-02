"""Offline regression tests for scoring, acquisition, and resume."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from reax_yardstick import common, serve


class StageTests(unittest.TestCase):
    def test_stage_rejects_different_pinned_identity(self):
        old = {"repo": "synthetic/old", "revision": "a" * 40}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            model = work / "model"
            model.mkdir()
            common.atomic_write_json(work / "staged.json", old)
            hub = Mock()
            with patch.dict("sys.modules", huggingface_hub=hub):
                for repo, revision in [("synthetic/new", old["revision"]), (old["repo"], "b" * 40)]:
                    with self.subTest(repo=repo, revision=revision), self.assertRaises(ValueError):
                        serve.stage(repo, revision, work)
                self.assertEqual(serve.stage(old["repo"], old["revision"], work), model)
            hub.snapshot_download.assert_not_called()
            self.assertEqual(common.read_json(work / "staged.json"), old)
