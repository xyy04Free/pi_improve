import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pi_improve import language
from pi_improve.train_lora import encode_example

SLOTS = dict(
    action="place",
    object="black bowl",
    relation="next to",
    reference="plate",
    destination="on the plate",
)


class LanguageTest(unittest.TestCase):
    def test_structured(self):
        text = "把盘子旁边的黑碗放在盘子上。"
        seen = []

        def predict(instruction):
            seen.append(instruction)
            return json.dumps(SLOTS)

        result = language.rewrite(text, "structured", predict)
        self.assertEqual(seen, [text])
        self.assertTrue(result["ok"])
        self.assertEqual(result["slots"], SLOTS)
        self.assertEqual(
            result["prompt"], "pick up the black bowl next to the plate and place it on the plate"
        )

    def test_raw_fallback_keeps_failed_examples(self):
        for raw in (
            "bad",
            "[]",
            '{"action":"open","action":"close"}',
            json.dumps(dict(SLOTS, destination="")),
            json.dumps(dict(SLOTS, reference="")),
            json.dumps(dict(SLOTS, action="turn_off")),
            json.dumps(dict(SLOTS, relation="under")),
            json.dumps(dict(SLOTS, object=42)),
            json.dumps(dict(SLOTS, task="forbidden")),
        ):
            with self.subTest(raw=raw):
                result = language.rewrite("原句", "structured", lambda _, value=raw: value)
                self.assertFalse(result["ok"])
                self.assertEqual(result["prompt"], "原句")
                self.assertTrue(result["error"])
                self.assertIsNone(result["slots"])
        self.assertFalse(language.rewrite("原句", "plain", lambda _: "")["ok"])

    def test_generation_failure_is_not_format_fallback(self):
        def fail(_):
            raise RuntimeError("CUDA out of memory")

        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            language.rewrite("原句", "structured", fail)

    def test_non_place(self):
        slots = dict(action="turn_on", object="stove", relation="", reference="", destination="")
        self.assertEqual(language.render_prompt(slots), "turn on the stove")

    def test_labels_only_supervise_assistant_and_eos(self):
        class Tokenizer:
            eos_token_id = 13

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return [1, 2, 3]

            def encode(self, text, **kwargs):
                self.answer = json.loads(text)
                return [4, 5]

        tokenizer = Tokenizer()
        ids, labels = encode_example(tokenizer, dict(instruction="例子", slots=SLOTS, task="hidden"))
        self.assertEqual(tokenizer.messages[-1], {"role": "user", "content": "例子\nEnglish JSON:"})
        self.assertNotIn("hidden", str(tokenizer.messages))
        self.assertEqual(tokenizer.answer, SLOTS)
        self.assertEqual(ids, [1, 2, 3, 4, 5, 13])
        self.assertEqual(labels, [-100, -100, -100, 4, 5, 13])

        tokenizer.apply_chat_template = lambda *a, **kw: [1] * 510
        with self.assertRaisesRegex(ValueError, "truncate"):
            encode_example(tokenizer, dict(id="too-long", instruction="长句", slots=SLOTS))

    def test_plain_cli_split_and_no_oracle(self):
        with tempfile.TemporaryDirectory() as d:
            data, output = Path(d) / "data.jsonl", Path(d) / "out.jsonl"
            rows = [
                dict(id=split, split=split, instruction="text " + split, task="hidden", slots="invalid")
                for split in ("train", "dev", "test")
            ]
            data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual(language.rows_from(data, "train"), rows[:1])
            argv = ["language", "--data", str(data), "--mode", "plain", "--output", str(output)]
            with patch("sys.argv", argv), patch.object(language, "make_generator") as factory:
                factory.return_value.return_value = "open the drawer"
                language.main()
                factory.return_value.assert_called_once_with("text test")
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["id"], "test")
            self.assertEqual(record["prompt"], "open the drawer")
            self.assertIsNone(record["slots"])

    def test_duplicate_ids_fail(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "data.jsonl"
            data.write_text('{"id":"a","split":"test","instruction":"x"}\n' * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                language.rows_from(data, "test")


if __name__ == "__main__":
    unittest.main()
