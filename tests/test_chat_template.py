import unittest
from pathlib import Path

from gemma4_mlx import GemmaTokenizer, apply_chat_template


MODEL_DIR = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it"


class ChatTemplateTests(unittest.TestCase):
    # Expected prompts and token IDs come from the checkpoint's Jinja template.
    def test_user_turn_and_optional_generation_prompt(self):
        messages = [{"role": "user", "content": "  Hello\nworld!  "}]
        completed = "<bos><|turn>user\nHello\nworld!<turn|>\n"
        self.assertEqual(apply_chat_template(messages), completed)
        self.assertEqual(
            apply_chat_template(messages, add_generation_prompt=True),
            completed + "<|turn>model\n",
        )

    def test_thinking_adds_system_turn_when_missing(self):
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(
            apply_chat_template(messages, enable_thinking=True, add_generation_prompt=True),
            "<bos><|turn>system\n<|think|>\n<turn|>\n"
            "<|turn>user\nhi<turn|>\n<|turn>model\n",
        )

    def test_multiturn_text_and_reference_token_ids(self):
        messages = [
            {"role": "system", "content": " 简短回答 "},
            {"role": "user", "content": " 你好 "},
            {
                "role": "assistant",
                "content": " <|channel>thought\nold inline\n<channel|>你好！ ",
                "reasoning": "old reasoning",
            },
            {"role": "user", "content": " 再见 "},
        ]
        expected = (
            "<bos><|turn>system\n<|think|>\n简短回答<turn|>\n"
            "<|turn>user\n你好<turn|>\n"
            "<|turn>model\n你好！<turn|>\n"
            "<|turn>user\n再见<turn|>\n"
            "<|turn>model\n"
        )
        prompt = apply_chat_template(messages, enable_thinking=True, add_generation_prompt=True)
        self.assertEqual(prompt, expected)
        self.assertEqual(
            GemmaTokenizer(MODEL_DIR).encode(prompt),
            [
                2, 105, 9731, 107, 98, 107, 238686, 238906, 49695, 106, 107,
                105, 2364, 107, 144626, 106, 107,
                105, 4368, 107, 144626, 237354, 106, 107,
                105, 2364, 107, 237921, 238377, 106, 107,
                105, 4368, 107,
            ],
        )

    def test_adjacent_assistant_messages_and_current_reasoning(self):
        messages = [
            {"role": "user", "content": "AB"},
            {
                "role": "assistant",
                "content": " <|channel>thought\nembedded<channel|> X ",
                "reasoning": "",
                "reasoning_content": " Reason ",
            },
            {"role": "assistant", "content": " Y "},
        ]
        self.assertEqual(
            apply_chat_template(messages),
            "<bos><|turn>user\nAB<turn|>\n"
            "<|turn>model\n<|channel>thought\n Reason \n<channel|>XY<turn|>\n",
        )

    def test_text_parts_use_official_whitespace(self):
        parts = [{"type": "text", "text": " A "}, {"type": "text", "text": " B "}]
        messages = [{"role": "system", "content": parts}, {"role": "user", "content": parts}]
        self.assertEqual(
            apply_chat_template(messages),
            "<bos><|turn>system\nA B <turn|>\n<|turn>user\nAB<turn|>\n",
        )

    def test_empty_input_and_null_content(self):
        self.assertEqual(apply_chat_template([]), "<bos>")
        self.assertEqual(
            apply_chat_template([{"role": "assistant", "content": None}]),
            "<bos><|turn>model\n<turn|>\n",
        )

    def test_rejects_unsupported_roles_calls_and_media(self):
        cases = [
            {"role": "tool", "content": "result"},
            {"role": "assistant", "tool_calls": [{"name": "example"}]},
            {"role": "user", "content": [{"type": "image"}]},
        ]
        for message in cases:
            with self.subTest(message=message), self.assertRaises(ValueError):
                apply_chat_template([message])
