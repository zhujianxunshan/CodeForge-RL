import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from codeforge.cli import main
from codeforge.io import read_jsonl


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.demo = self.root / "demo"

    def cli(self, *argv, success=True):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(map(str, argv)))
        self.assertEqual(code, 0 if success else 1, err.getvalue())
        if success:
            return json.loads(out.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("Traceback", err.getvalue())
        return err.getvalue()

    def test_offline_demo_and_outputs(self):
        loaded = "torch" in sys.modules
        result = self.cli("demo", "--out", self.demo)
        self.assertEqual("torch" in sys.modules, loaded)
        self.assertEqual(result["trials"], 10)
        self.assertEqual(result["training_rows"], {"sft": 3, "grpo": 2, "dpo": 2, "review": 1})
        self.assertTrue(Path(result["report"]).is_file())
        tasks = self.demo / "tasks.jsonl"
        self.assertEqual(self.cli("validate", "--tasks", tasks), {"train": 3, "dev": 1, "test": 1})
        source = self.demo / "trajectories.jsonl"
        saved = source.read_bytes()
        counts = self.cli("build-data", "--input", source, "--out", self.root / "train")
        for name, count in counts.items():
            data = read_jsonl(self.root / "train" / f"{name}.jsonl")
            self.assertEqual(len(data), count)
            self.assertTrue(all(row["split"] == "train" for row in data))
            self.assertEqual(data, read_jsonl(self.demo / "train" / f"{name}.jsonl"))
        self.cli("evaluate", "--input", source, "--baseline", source, "--out", self.root / "eval")
        report = json.loads((self.root / "eval" / "report.json").read_text())
        self.assertEqual(report["splits"]["dev"]["comparison"]["delta_pp"]["first_rate"], 0)
        self.cli("demo", "--out", self.demo, success=False)
        self.assertEqual(source.read_bytes(), saved)

    def test_bad_json_line_and_empty_pool(self):
        self.cli("demo", "--out", self.demo)
        source = self.root / "bad.jsonl"
        source.write_text("\nnot JSON\n")
        self.assertIn("bad.jsonl:2", self.cli("validate", "--tasks", source, success=False))
        rows = read_jsonl(self.demo / "trajectories.jsonl")
        source.write_text(json.dumps(next(r for r in rows if r["split"] == "test")))
        output = self.root / "train"
        error = self.cli("build-data", "--input", source, "--out", output, success=False)
        self.assertIn("No training", error)
        self.assertFalse(output.exists())

    @unittest.skipUnless(
        os.environ.get("CODEFORGE_DOCKER_TESTS") == "1",
        "Opt in to rejudging the full example in Docker",
    )
    def test_docker_replays_all_bundled_examples(self):
        self.cli("demo", "--out", self.demo)
        out = self.root / "judged.jsonl"
        self.cli(
            "judge",
            "--tasks",
            self.demo / "tasks.jsonl",
            "--workers",
            "2",
            "--input",
            self.demo / "candidates.jsonl",
            "--out",
            out,
        )
        self.assertEqual(read_jsonl(out), read_jsonl(self.demo / "trajectories.jsonl"))
