import io
import json
import re
import unittest
from collections import Counter, defaultdict

from data.import_para import DATA, build_slice, normalized
from pi_improve.language import render_prompt, validate_slots


class InstructionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]

    def test_no_overlapping_ids_instructions_tasks_or_slot_labels(self):
        ids, texts, splits = set(), set(), {}
        for row in self.rows:
            with self.subTest(id=row["id"]):
                self.assertRegex(row["id"], r"^[a-z0-9-]+$")
                self.assertNotIn(row["id"], ids)
                ids.add(row["id"])
                text = normalized(row["instruction"])
                self.assertTrue(text)
                self.assertNotIn(text, texts)
                texts.add(text)
                label = tuple(sorted(row["slots"].items()))
                for key in (row["task"], label):
                    self.assertEqual(splits.setdefault(key, row["split"]), row["split"])
        self.assertEqual(Counter(r["split"] for r in self.rows), {"train": 126, "dev": 18, "test": 27})

    def test_consistent_controls_and_labels(self):
        groups = defaultdict(list)
        for row in self.rows:
            with self.subTest(id=row["id"]):
                self.assertIn(row["suite"], ("libero_spatial", "libero_object", "libero_goal"))
                self.assertRegex(row["task"], r"^[a-z0-9_]+$")
                self.assertEqual(row["slots"], validate_slots(row["slots"]))
                self.assertEqual(render_prompt(row["slots"]), row["task"].replace("_", " "))
                self.assertEqual(
                    bool(re.search(r"[\u4e00-\u9fff]", row["instruction"])), row["kind"] == "zh"
                )
                if row["kind"] == "canonical":
                    self.assertEqual(row["instruction"], row["task"].replace("_", " "))
                groups[row["suite"], row["task"]].append(row)
        self.assertEqual(len(groups), 19)
        for key, group in groups.items():
            with self.subTest(task=key):
                self.assertEqual(Counter(r["kind"] for r in group), {"canonical": 1, "zh": 4, "en": 4})
                self.assertTrue(all(r["slots"] == group[0]["slots"] for r in group))

    def test_para_excludes_train_dev_and_duplicates(self):
        csv = (
            "original_instruction,new_instruction\n"
            "put the bowl on the stove,Some training instruction\n"
            "put the wine bottle on top of the cabinet,An instruction from dev\n"
            "put the bowl on the plate,Put the bowl on the plate!\n"
            "put the bowl on the plate,Move the bowl onto the plate\n"
            "put the bowl on the plate,move the bowl onto the plate.\n"
            'put the bowl on the plate,"Grab the bowl, then put it onto the plate."\n'
        )
        full = build_slice(io.StringIO(csv), self.rows)
        self.assertEqual(len(full), 3)
        self.assertEqual(full[0]["kind"], "canonical")
        self.assertTrue(all(row["slot_source"] == "task" for row in full[1:]))
        self.assertEqual({r["split"] for r in full}, {"test"})
        self.assertEqual({r["task"] for r in full}, {"put_the_bowl_on_the_plate"})
        self.assertEqual(build_slice(io.StringIO(csv), self.rows, limit=1), full[:2])

    def test_para_invalid_input(self):
        for csv in (
            "missing,headers\nx,y\n",
            "original_instruction,new_instruction\nunknown,other\n",
            "original_instruction,new_instruction\nput the bowl on the plate,\n",
        ):
            with self.subTest(csv=csv), self.assertRaises(ValueError):
                build_slice(io.StringIO(csv), self.rows)


if __name__ == "__main__":
    unittest.main()
