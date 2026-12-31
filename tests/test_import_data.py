import argparse
import csv
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from codeforge.cli import main
from codeforge.import_data import add_arguments, run
from codeforge.io import case_digest, dump, load_tasks

ROW = {
    "id": "ink",
    "split": "train",
    "problem": "Read a label count and print four times that count.",
    "public": [{"input": "3\n", "output": "12\n"}],
    "hidden": [{"input": "-2\n", "output": "-8\n"}],
}
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "import-data"


class ImportDataTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.out = self.root / "private" / "tasks.jsonl"
        self.parser = argparse.ArgumentParser()
        add_arguments(self.parser)

    def source(self, *rows, name="source.jsonl"):
        path = self.root / name
        dump(path, rows, lines=path.suffix == ".jsonl")
        return path

    def ingest(self, *args, mapping=None):
        if mapping is not None:
            path = self.root / "mapping.json"
            path.write_text(json.dumps(mapping), encoding="utf-8")
            args = (*args, "--mapping", path)
        return run(self.parser.parse_args([str(arg) for arg in (*args, "--out", self.out)]))

    def test_readme_example_and_no_overwrite(self):
        args = ("--input", EXAMPLES / "problems.json", "--mapping", EXAMPLES / "mapping.json")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["import-data", *map(str, args), "--out", str(self.out)]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["tasks"], {"train": 2, "dev": 1, "test": 1})
        self.assertEqual(result["cases"], {"public": 4, "hidden": 8})
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        rows = load_tasks(self.out)
        self.assertEqual([r["id"] for r in rows], ["1", "2", "3", "4"])
        self.assertEqual(rows[2]["split"], "dev")
        self.assertEqual(rows[2]["hidden"][0], {"input": "y\n", "output": "0\n"})
        with self.assertRaises(FileExistsError):
            self.ingest(*args)
        self.assertEqual(load_tasks(self.out), rows)

    def test_split_files_preserve_judge_settings_and_exclude_solutions(self):
        row = dict(ROW, output_kib=128, casefold=True)
        row["cases_sha256"] = case_digest(row)
        a = self.source(dict(row, solutions=["do not publish"]))
        task = {
            "id": "birds",
            "problem": "Count pairs of birds.",
            "public": {"input": ["x"], "output": ["a"]},
            "hidden": {"input": "y", "output": "b"},
        }
        b = self.source(task, name="dev.json")
        self.ingest("--train", a, "--dev", b)
        train, dev = load_tasks(self.out)
        self.assertEqual(train, row)
        self.assertEqual(dev["split"], "dev")
        self.assertEqual(dev["public"], [{"input": "x", "output": "a"}])
        self.assertEqual(dev["hidden"], [{"input": "y", "output": "b"}])

    def test_explicit_single_pool_preserves_order_and_requires_private_remainder(self):
        io = {"inputs": ["3\n", "-2\n"], "outputs": ["12\n", "-8\n"]}
        row = {"problem_id": "ink", "question": ROW["problem"]}
        mapping = {
            "id": "problem_id",
            "problem": "question",
            "cases": "input_output",
            "input": "inputs",
            "output": "outputs",
        }
        source = self.source(dict(row, input_output=json.dumps(io)))
        for options in [(), ("--public-count", 0), ("--public-count", 2)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.ingest("--train", source, *options, mapping=mapping)
            self.assertFalse(self.out.exists())
        bad = dict(row, input_output=json.dumps(dict(io, fn_name="solve")))
        other = self.source(bad, name="function.json")
        with self.assertRaisesRegex(ValueError, "function calls"):
            self.ingest("--train", other, "--public-count", 1, mapping=mapping)
        self.ingest("--train", source, "--public-count", 1, mapping=mapping)
        self.assertEqual(load_tasks(self.out), [ROW])

    def test_explicitly_keep_all_evaluation_cases_hidden(self):
        row = {
            "id": "test-id",
            "problem": "Compute a small sum.",
            "tests": ROW["public"] + ROW["hidden"],
        }
        source = self.source(row)
        self.ingest("--test", source, "--public-count", 0, mapping={"cases": "tests"})
        (task,) = load_tasks(self.out)
        self.assertEqual(task["public"], [])
        self.assertEqual(task["hidden"], row["tests"])
        self.assertEqual(task["split"], "test")

    def test_csv_nested_fields_and_multiline_question(self):
        path = self.root / "source.csv"
        title = "Read, then count.\nPrint the result."
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "split", "problem", "cases", "casefold", "output_kib"])
            writer.writerow(["ink", "train", title, json.dumps(ROW), "false", 256])
        self.ingest("--input", path, mapping={"public": "cases.public", "hidden": "cases.hidden"})
        self.assertEqual(
            load_tasks(self.out), [dict(ROW, problem=title, casefold=False, output_kib=256)]
        )

    def test_multiple_shards_are_all_checked_and_concatenated(self):
        second = dict(ROW, id="second", problem="A fresh task")
        a = self.source(ROW)
        b = self.source(second, name="second.json")
        for flag in ("--input", "--train"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Duplicate task id"):
                self.ingest(flag, a, flag, b, flag, a)
            self.assertFalse(self.out.exists())
        result = self.ingest("--train", a, "--train", b)
        self.assertEqual(result["tasks"], {"train": 2})
        self.assertEqual(load_tasks(self.out), [ROW, second])

    def test_parquet_nested_structs_or_optional_install_hint(self):
        path = self.root / "source.parquet"
        if importlib.util.find_spec("pyarrow") is None:
            with self.assertRaisesRegex(ValueError, r"codeforge-rl\[parquet\]"):
                self.ingest("--input", path)
            self.assertFalse(self.out.exists())
            return

        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist([ROW]), path)
        self.ingest("--input", path)
        self.assertEqual(load_tasks(self.out), [ROW])

    def test_reject_sources_with_conflicting_splits(self):
        source = self.source(dict(ROW, partition="test"))
        for args, mapping in [
            ((), {}),
            (("--train", source, "--input", source), {}),
            (("--dev", source), {}),
            (("--input", source), {"split": "partition"}),
            (("--input", source), {"split_values": {"train": "test"}}),
            (("--input", source), {"splits": "partition"}),
            (("--input", source), {"public": "hidden"}),
            (("--input", source, "--public-count", 1), {}),
            (("--input", source), {"problem": "missing"}),
        ]:
            with self.subTest(args=args, mapping=mapping), self.assertRaises(ValueError):
                self.ingest(*args, mapping=mapping)
            self.assertFalse(self.out.exists())

    def test_errors_on_later_records_leave_no_partial_file(self):
        for i, changes in enumerate(
            [
                {"id": " ink "},
                {"problem": " \n" + ROW["problem"], "split": "test"},
                {"hidden": ROW["public"]},
                {"hidden": [{"input": "3\n", "output": "5\n"}]},
                {"public": []},
                {"public": {"input": ["a"], "output": []}},
                {"hidden": {"input": [["x"]], "output": ["y"]}},
                {"cases_sha256": "f" * 64},
                {"split": "validation"},
                {"id": True},
            ]
        ):
            bad = dict(ROW, id="new", problem="Different problem")
            bad.update(changes)
            source = self.source(ROW, bad, name=f"bad{i}.jsonl")
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "record 2"):
                self.ingest("--input", source)
            self.assertEqual(list(self.out.parent.iterdir()), [])

    def test_reject_ambiguous_or_malformed_input(self):
        for name, text in [
            ("a.jsonl", '{"id": "x", "id": "y"}'),
            ("b.json", '{"id": "x"}'),
            ("c.csv", "id,id\n1,2\n"),
            ("d.csv", "name,id\n1,2,3\n"),
            ("e.jsonl", "  \n"),
            ("f.json", "[1]"),
            ("g.txt", "input"),
        ]:
            path = self.root / name
            path.write_text(text, encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.ingest("--input", path)
            self.assertFalse(self.out.exists())
