import unittest

from src.config import Settings
from src.gold_reference import load_gold_reference, split_gold_reference
from src.opensource_pipeline import _build_segments
from src.quality import heuristic_assess
from src.reading_order import TextBox, boxes_to_text


def make_box(text, x, y=0, w=10, h=100, confidence=0.95):
    return TextBox(
        text=text,
        box=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        confidence=confidence,
    )


class CalibrationTests(unittest.TestCase):
    def test_gold_references_load_by_source_filename(self):
        page = load_gold_reference("unnamed.jpg")
        self.assertIsNotNone(page)
        self.assertIn("批判而已。", page.text)
        self.assertEqual(len(split_gold_reference(page.text)), 5)

        page_2 = load_gold_reference("unnamed (1).jpg")
        self.assertIsNotNone(page_2)
        self.assertIn("赤潮汎濫", page_2.text)
        self.assertEqual(len(split_gold_reference(page_2.text)), 5)

    def test_vertical_order_is_right_to_left_then_top_to_bottom(self):
        boxes = [
            make_box("左", 0),
            make_box("右下", 100, y=50),
            make_box("中", 50),
            make_box("右上", 100, y=0),
        ]

        self.assertEqual(boxes_to_text(boxes).splitlines(), ["右上右下", "中", "左"])

    def test_short_fragment_is_not_rejected_for_low_confidence_alone(self):
        assessment = heuristic_assess("巴。", confidence=0.79)

        self.assertTrue(assessment.ok)
        self.assertNotIn("OCR 信心低", assessment.reason)

    def test_short_fragment_merges_into_previous_unfinished_segment(self):
        boxes = [
            make_box("之參考；至於或是或非，或功或罪，只得留待後人之批", 100, confidence=0.96),
            make_box("巴。", 50, confidence=0.79),
        ]

        segments = _build_segments(boxes, Settings(), use_llm=False)

        self.assertEqual(len(segments), 1)
        self.assertTrue(segments[0].ok)
        self.assertEqual(
            segments[0].cleaned,
            "之參考；至於或是或非，或功或罪，只得留待後人之批巴。",
        )


if __name__ == "__main__":
    unittest.main()
