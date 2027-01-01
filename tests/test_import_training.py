import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from codeforge.cli import main
from codeforge.io import case_digest, dump, read_jsonl
from codeforge.training import _read_training

PAIR = {
    "id": 27,
    "problem": "Read a number. Print its double.",
    "split": "train",
    "target": "print(int(input()) * 2)",
    "rejected": "print(input())",
}
CATALOG = {
    "id": "27",
    "problem": PAIR["problem"],
    "split": "train",
    "public": [{"input": "3", "output": "6"}],
    "hidden": [{"input": "9", "output": "18"}],
}


USER = dict(role="user", content=PAIR["problem"])
GOOD = dict(role="assistant", content="```python\n" + PAIR["target"] + "\n```")
BAD = dict(role="assistant", content=PAIR["rejected"])
CHAT = dict(id=27, split="train", chosen=[USER, GOOD], rejected=[USER, BAD])


class OfflineLabels(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.catalog = self.write([CATALOG])
        self.out = self.root / "private" / "train.jsonl"

    def write(self, rows, name=None):
        if not name:
            name = f"source{len(list(self.root.iterdir()))}.jsonl"
        path = self.root / name
        dump(path, rows, lines=name.endswith(".jsonl"))
        return path

    def invoke(self, *paths, method="dpo", mapping=None, extras=(), error=None, out=None):
        out = out or self.out
        args = ["import-training", "--method", method, "--out", str(out)]
        for path in paths:
            args.extend(["--input", str(path)])
        if mapping is not None:
            args.extend(
                [
                    "--mapping",
                    str(self.write(mapping, f"mapping{len(list(self.root.iterdir()))}.json")),
                ]
            )
        args.extend(map(str, extras))
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as stdout:
            code = main(args)
        if error is not None:
            self.assertEqual(code, 1, err.getvalue())
            self.assertIn(error, err.getvalue())
            return None
        self.assertEqual(code, 0, err.getvalue())
        return json.loads(stdout.getvalue())

    def test_paired_negatives_import_and_consistent_labels(self):
        source = dict(PAIR, second="print(0)")
        mapped = {"rejected_alt": "second"}
        self.invoke(self.write([source]), mapping=mapped)
        self.assertEqual(read_jsonl(self.out)[0]["rejected_alt"], source["second"])
        triple = dict(PAIR, rejected_alt=source["second"])
        for i, (rows, error) in enumerate(
            [
                ([triple, PAIR], "every row"),
                ([dict(triple, rejected_alt=PAIR["target"])], "three distinct"),
                (
                    [triple, dict(triple, target=source["second"], rejected_alt="print(999)")],
                    "both positive and negative",
                ),
            ]
        ):
            self.invoke(self.write(rows), out=self.root / f"bad{i}", error=error)
        self.invoke(
            self.write(
                [triple, dict(triple, rejected=triple["rejected_alt"], rejected_alt="print(7)")]
            ),
            out=self.root / "ok",
        )

    def test_chat_example_matches_flat_files_for_both_stages(self):
        examples = Path(__file__).resolve().parents[1] / "examples" / "import-data"
        for method in ("sft", "dpo"):
            flat, chat = (self.root / f"{method}-{name}" for name in ("flat", "chat"))
            self.invoke(examples / "chat-pairs.json", method=method, extras=["--chat"], out=chat)
            self.invoke(
                examples / "preferences.json",
                method=method,
                mapping={"problem": "question", "target": "chosen"},
                out=flat,
            )
            self.assertEqual(chat.read_bytes(), flat.read_bytes())
            self.assertEqual(len(read_jsonl(chat)), 2)

    def test_chat_preferences_with_implicit_and_explicit_prompt(self):
        explicit = dict(CHAT, prompt=[USER], chosen=[GOOD], rejected=[BAD])
        result = self.invoke(
            self.write([CHAT, explicit]), extras=["--chat", "--tasks", self.catalog]
        )
        self.assertEqual((result["rows"], result["duplicates"]), (1, 1))
        self.assertFalse(result["execution_verified"])
        self.assertEqual(
            read_jsonl(self.out),
            [dict(PAIR, id="27", kind="first", cases_sha256=case_digest(CATALOG))],
        )

    def test_chat_supervision_accepts_single_answers_or_paired_chats(self):
        rows = [
            dict(id=27, split="train", messages=[USER, GOOD]),
            dict(id=27, split="train", prompt=[USER], completion=[GOOD]),
            CHAT,
            dict(CHAT, prompt=[USER], chosen=[GOOD], rejected=[BAD]),
        ]
        counts = self.invoke(self.write(rows), method="sft", extras=["--chat"])
        self.assertEqual((counts["rows"], counts["duplicates"]), (1, 3))
        expected = dict(PAIR, id="27", kind="first")
        del expected["rejected"]
        self.assertEqual(read_jsonl(self.out), [expected])

    def test_chat_mapping_and_csv_json_columns(self):
        path = self.root / "messages.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["key", "conversation"])
            writer.writerow([27, json.dumps(dict(accepted=[USER, GOOD], other=[USER, BAD]))])
        fields = dict(id="key", chosen="conversation.accepted", rejected="conversation.other")
        self.invoke(path, mapping=fields, extras=["--chat"], error="--assume-train")
        self.invoke(path, mapping=fields, extras=["--chat", "--assume-train"])
        self.assertEqual(read_jsonl(self.out), [dict(PAIR, id="27", kind="first")])

    def test_chat_rejects_ambiguous_or_mismatched_prompts_atomically(self):
        for row, error in (
            (dict(CHAT, rejected=[dict(USER, content="different"), BAD]), "same user"),
            (dict(CHAT, chosen=[USER, BAD, USER, GOOD]), "single-turn"),
            (dict(CHAT, prompt=[USER]), "single-turn"),
            (dict(CHAT, messages=[USER, GOOD]), "chosen/rejected"),
            (dict(CHAT, problem="a different problem"), "disagrees"),
            (dict(CHAT, chosen=[USER, dict(GOOD, tool_calls=[])]), "role=assistant"),
            (dict(CHAT, chosen=[dict(USER, role="system"), GOOD]), "role=user"),
            (dict(CHAT, rejected=[USER, dict(BAD, content=[])]), "role=assistant"),
            (dict(CHAT, chosen=[USER, dict(GOOD, content="")]), "role=assistant"),
            (dict(CHAT, rejected=[USER, GOOD]), "Identical"),
            (dict(CHAT, split="dev"), "only training"),
            (dict(CHAT, kind="repair"), "kind"),
            (dict(CHAT, feedback="failed"), "first-answer"),
            (dict(CHAT, tools=[{}]), "first-answer"),
        ):
            with self.subTest(error=error):
                self.invoke(
                    self.write([CHAT, row]), extras=["--chat", "--assume-train"], error=error
                )
                self.assertFalse(self.out.exists())
        self.invoke(self.write([CHAT]), error="problem")
        self.invoke(
            self.write([CHAT]),
            extras=["--chat"],
            mapping={"problem": "text"},
            error="known training",
        )
        self.assertFalse(self.out.exists())

    def test_csv_nested_solutions_roundtrip_and_drop_unused_fields(self):
        path = self.root / "custom.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["key", "question", "programs", "split", "unrelated"])
            writer.writerow(
                [
                    27,
                    PAIR["problem"],
                    json.dumps(
                        {"picked": "```py\n" + PAIR["target"] + "\n```", "other": PAIR["rejected"]}
                    ),
                    "train",
                    "private",
                ]
            )
        mapping = {
            "id": "key",
            "problem": "question",
            "target": "programs.picked",
            "rejected": "programs.other",
        }
        result = self.invoke(path, path, mapping=mapping, extras=["--tasks", self.catalog])
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["duplicates"], 1)
        self.assertTrue(result["catalog_checked"])
        self.assertFalse(result["execution_verified"])
        rows, _ = _read_training(SimpleNamespace(method="dpo", data=self.out, tasks=self.catalog))
        self.assertEqual(
            rows, [dict(PAIR, id="27", kind="first", cases_sha256=case_digest(CATALOG))]
        )
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        original = self.out.read_bytes()
        self.invoke(path, error="exists")
        self.assertEqual(original, self.out.read_bytes())

    def test_missing_split_requires_explicit_choice_and_ids_are_stable(self):
        row = {"prompt": PAIR["problem"], "code": PAIR["target"]}
        path = self.write([row, dict(row, code="print(2 * int(input()))")], "training.json")
        mapping = {"problem": "prompt", "target": "code"}
        flags = {"method": "sft", "mapping": mapping}
        self.invoke(path, error="--assume-train", **flags)
        result = self.invoke(path, extras=["--assume-train"], **flags)
        self.assertEqual((result["tasks"], result["first"], result["rows"]), (1, 2, 2))
        rows, _ = _read_training(SimpleNamespace(method="sft", data=self.out, tasks=None))
        self.assertEqual(rows[0]["id"], rows[1]["id"])
        self.assertNotIn("code", rows[0])
        self.assertNotIn("rejected", rows[0])
        self.assertEqual(rows[0]["kind"], "first")

    def test_plain_program_indentation_survives_import(self):
        text = "  print(0)\n"
        self.invoke(self.write([dict(PAIR, rejected=text)]))
        self.assertEqual(read_jsonl(self.out)[0]["rejected"], text)

    def test_mixed_prompts_and_repair(self):
        retry = dict(PAIR, code="print(3)", feedback="Wrong output", public_ok=False)
        result = self.invoke(self.write([PAIR, retry]))
        self.assertEqual((result["first"], result["repair"]), (1, 1))
        first, repair = read_jsonl(self.out)
        self.assertEqual(first["kind"], "first")
        self.assertEqual(repair["kind"], "repair")
        self.assertEqual(repair["code"], retry["code"])

    def test_checks_are_atomic(self):
        for row, error in (
            (dict(PAIR, split="test"), "only training"),
            (dict(PAIR, id=True), "ID"),
            (dict(PAIR, problem="Another problem"), "identity"),
            (dict(PAIR, feedback="failed"), "model text"),
            (dict(PAIR, code="print(3)"), "Unexpected failed"),
            (dict(PAIR, target=PAIR["rejected"]), "Identical"),
            (dict(PAIR, target=PAIR["rejected"], rejected=PAIR["target"]), "positive and negative"),
            (
                dict(PAIR, kind="repair", code="a", feedback="b", public_ok=True),
                "observable public",
            ),
            (dict(PAIR, kind="other"), "kind"),
            (dict(PAIR, target="```python\nprint(2)\n```\nAnd so on."), "code block"),
            (dict(PAIR, target=""), "Empty"),
            (dict(PAIR, cases_sha256="oo"), "cases_sha256"),
        ):
            with self.subTest(error=error):
                self.invoke(self.write([PAIR, row]), extras=["--assume-train"], error=error)
                self.assertFalse(self.out.exists())
        self.invoke(self.write([]), error="Empty input")
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.iterdir()))

    def test_catalog_and_mapped_split_are_enforced(self):
        row = dict(PAIR, source={"part": "train"})
        path = self.write([dict(row, split="dev")])
        self.invoke(
            path, mapping={"split": "source.part"}, extras=["--assume-train"], error="only training"
        )
        self.invoke(
            self.write([dict(PAIR, cases_sha256="0" * 64)]),
            extras=["--tasks", self.catalog],
            error="fingerprint",
        )
        self.invoke(
            self.write([dict(PAIR, id=28)]), extras=["--tasks", self.catalog], error="training task"
        )
        self.invoke(self.write([PAIR]), mapping={"problem": "x", "target": "x"}, error="distinct")
        self.assertFalse(self.out.exists())
