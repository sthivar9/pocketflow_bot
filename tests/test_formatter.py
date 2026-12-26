from __future__ import annotations

import unittest

from juli.formatter import (
    format_card,
    format_variation_instruction,
    markdown_to_telegram_html,
    pick_next_style,
    reset_style_tracker,
    split_raw_text,
    strip_markdown_plain,
)


class FormatterTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_style_tracker()

    def test_markdown_to_telegram_html_converts_and_escapes(self) -> None:
        raw = (
            "### Daily Update\n"
            "> Stay curious & keep <learning>!\n"
            "- **Bold** and *italic* and `code_val < 1`\n"
            "- Check [GitHub](https://github.com/sthivar9/pocketflow_bot)\n"
            "- Unsafe [Bad](javascript:alert(1))\n"
            "```python\nprint('x < y')\n```"
        )
        out = markdown_to_telegram_html(raw)
        self.assertIn("<b>Daily Update</b>", out)
        self.assertIn("<blockquote>Stay curious &amp; keep &lt;learning&gt;!</blockquote>", out)
        self.assertIn("• <b>Bold</b> and <i>italic</i> and <code>code_val &lt; 1</code>", out)
        self.assertIn('<a href="https://github.com/sthivar9/pocketflow_bot">GitHub</a>', out)
        self.assertNotIn('<a href="javascript:', out)
        self.assertIn("<pre><code>print('x &lt; y')</code></pre>", out)

    def test_style_rotation_never_repeats_consecutive_messages(self) -> None:
        styles = [pick_next_style(42, "greeting:morning").name for _ in range(5)]
        for a, b in zip(styles, styles[1:]):
            self.assertNotEqual(a, b)
        self.assertEqual(len(set(styles[:4])), 4)

    def test_format_card_and_variation_instruction_differ(self) -> None:
        card_a = format_card("Morning", [("Highlights", ["One", "Two"])], chat_id=7, category="test")
        card_b = format_card("Morning", [("Highlights", ["One", "Two"])], chat_id=7, category="test")
        self.assertNotEqual(card_a, card_b)

        instr_a = format_variation_instruction(9, "chat")
        instr_b = format_variation_instruction(9, "chat")
        self.assertNotEqual(instr_a, instr_b)

    def test_strip_markdown_plain_and_split_raw_text(self) -> None:
        self.assertEqual(strip_markdown_plain("**Hi** [link](https://example.com)"), "Hi link (https://example.com)")
        chunks = split_raw_text("Line 1\n\nLine 2\n\nLine 3", max_length=10)
        self.assertEqual(chunks, ["Line 1", "Line 2", "Line 3"])


if __name__ == "__main__":
    unittest.main()
