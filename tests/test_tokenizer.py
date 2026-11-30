import unittest
from pathlib import Path

from gemma4_mlx import GemmaTokenizer


MODEL_DIR = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it"


class GemmaTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = GemmaTokenizer(MODEL_DIR)

    def test_reference_ids(self):
        references = {
            "": [],
            "Hello world!": [9259, 1902, 236888],
            "你好，世界！": [144626, 236900, 12811, 237354],
            # These two strings exercise the checkpoint's BPE patch.
            "CYCLONEDB": [137183, 183870],
            "𡉺": [478, 399, 375, 424],
        }
        for text, ids in references.items():
            with self.subTest(text=text):
                self.assertEqual(self.tokenizer.encode(text), ids)
                self.assertEqual(self.tokenizer.decode(ids), text)

    def test_multilingual_and_whitespace_round_trip(self):
        text = "  English\t中文\r\n\nالعربية हिन्दी 日本語 🧑🏽‍💻 e\u0301  "
        ids = self.tokenizer.encode(text)
        self.assertEqual(self.tokenizer.decode(iter(ids)), text)
        self.assertEqual("".join(self.tokenizer.decode_stream(iter(ids))), text)

    def test_special_tokens(self):
        references = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "<|tool_response>": 50,
            "<|think|>": 98,
            "<|channel>": 100,
            "<channel|>": 101,
            "<|turn>": 105,
            "<turn|>": 106,
            "<|video|>": 258884,
        }
        for token, token_id in references.items():
            with self.subTest(token=token):
                self.assertEqual(self.tokenizer.get_special_token_id(token), token_id)
                self.assertEqual(self.tokenizer.encode(token), [token_id])
        with self.assertRaises(KeyError):
            self.tokenizer.get_special_token_id("Hello")

    def test_special_tokens_in_text(self):
        text = "<bos><|turn>user\n你好<turn|>\n"
        ids = [2, 105, 2364, 107, 144626, 106, 107]
        self.assertEqual(self.tokenizer.encode(text), ids)
        self.assertEqual(self.tokenizer.decode(ids), text)
        self.assertEqual(self.tokenizer.decode(ids, skip_special_tokens=True), "user\n你好\n")
        self.assertEqual("".join(self.tokenizer.decode_stream(ids)), text)
        streamed = self.tokenizer.decode_stream(ids, skip_special_tokens=True)
        self.assertEqual("".join(streamed), "user\n你好\n")

    def test_stream_yields_without_reading_ahead(self):
        received = []

        def token_ids():
            for token_id in [478, 399, 375, 424, 236888]:
                received.append(token_id)
                yield token_id

        stream = self.tokenizer.decode_stream(token_ids())
        self.assertEqual(received, [])
        self.assertEqual(next(stream), "𡉺")
        self.assertEqual(received, [478, 399, 375, 424])
        self.assertEqual(list(stream), ["!"])

    def test_stream_flushes_buffered_tail(self):
        for ids in ([], [2], [478, 399], self.tokenizer.encode("�")):
            with self.subTest(ids=ids):
                stream = self.tokenizer.decode_stream(ids, skip_special_tokens=True)
                self.assertEqual("".join(stream), self.tokenizer.decode(ids, skip_special_tokens=True))
        stream = self.tokenizer.decode_stream([478, 399, 375, 424, 478])
        self.assertEqual(list(stream), ["𡉺", "�"])

    def test_streams_do_not_share_state(self):
        first = self.tokenizer.decode_stream([478, 399, 375, 424, 236888])
        second = self.tokenizer.decode_stream([2, 1])
        self.assertEqual(next(first), "𡉺")
        self.assertEqual(list(second), ["<bos>", "<eos>"])
        self.assertEqual(list(first), ["!"])

    def test_file_path_and_missing_file(self):
        tokenizer = GemmaTokenizer(MODEL_DIR / "tokenizer.json")
        self.assertEqual(tokenizer.encode("Hello world!"), [9259, 1902, 236888])
        with self.assertRaises(FileNotFoundError):
            GemmaTokenizer(MODEL_DIR / "missing-tokenizer.json")
