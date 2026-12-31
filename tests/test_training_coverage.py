import copy
import json
import unittest

from codeforge.training.coverage import describe


class TrainingCoverage(unittest.TestCase):
    def test_prior_answers_same_program_different_task_and_changed_prompts(self):
        answer = dict(id="private-task", kind="first", target="print(2)", cases_sha256="a" * 64)
        repair = dict(answer, kind="repair", code="print(1)", feedback="private-feedback")
        other = dict(repair, id="another-task")
        stages = [
            (dict(method="sft", name="warm"), [answer, repair, other]),
            (
                dict(method="dpo", name="pairs", preference_loss="rpo", rpo_anchor="problem"),
                [
                    dict(repair, rejected=repair["code"]),
                    dict(other, target="print(3)", rejected=other["target"]),
                    dict(answer, id="third-task", rejected="print(3)"),
                ],
            ),
        ]
        original = copy.deepcopy(stages)
        audit = describe(stages)
        self.assertEqual(original, stages)
        warm, pairs = audit["stages"].values()
        self.assertEqual((warm["rows"], warm["tasks"], warm["unique_targets"]), (3, 2, 2))
        self.assertEqual((warm["both_tasks"], warm["repair_only_tasks"]), (1, 1))
        self.assertEqual(
            (pairs["first"], pairs["repair"], pairs["extra_problem_prompts"]), (1, 2, 2)
        )
        self.assertEqual((pairs["new_tasks"], pairs["targets_seen_earlier"]), (1, 1))
        self.assertEqual((pairs["rejected_copies"], pairs["missing_case_hashes"]), (1, 0))
        self.assertEqual(audit["tasks"], 3)
        self.assertEqual(audit["unique_targets"], 4)
        self.assertEqual(audit["unique_rejections"], 3)
        self.assertEqual(audit["targets_also_rejected"], 1)
        self.assertNotRegex(json.dumps(audit), "private|another-task|third-task|print|aaaa")

    def test_grpo_states_are_not_supervision_targets(self):
        state = dict(id="p", kind="first", target="extra-field")
        states = [state, dict(id="q", kind="repair")]
        audit = describe([(dict(method="grpo", name="online"), states)])
        self.assertEqual(audit["tasks"], 2)
        self.assertEqual(audit["unique_targets"], 0)
        self.assertEqual(audit["stages"]["online"]["missing_case_hashes"], 2)
        self.assertNotIn("unique_targets", audit["stages"]["online"])

    def test_reuse_uses_exact_text_including_python_indentation(self):
        pair = dict(id="example", kind="repair", code="x", target=" x", rejected="x\n")
        audit = describe([(dict(method="dpo", name="initial"), [pair, pair])])
        self.assertEqual(audit["targets_also_rejected"], 0)
        self.assertEqual(audit["stages"]["initial"]["rejected_copies"], 0)
        self.assertEqual(audit["stages"]["initial"]["extra_problem_prompts"], 0)
        self.assertEqual(audit["unique_rejections"], 1)
