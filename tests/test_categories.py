"""Unit tests for OptiSort category mapping."""

import unittest

from optisort.categories import classify_label, get_category_color_bgr


class TestCategories(unittest.TestCase):
    def test_known_coco_labels_map_to_material_categories(self) -> None:
        self.assertEqual(classify_label("bottle"), "Plastic")
        self.assertEqual(classify_label("wine glass"), "Glass")
        self.assertEqual(classify_label("fork"), "Metal")
        self.assertEqual(classify_label("book"), "Paper")
        self.assertEqual(classify_label("apple"), "Organic")

    def test_unknown_label_falls_back_to_other(self) -> None:
        self.assertEqual(classify_label("bicycle"), "Other")

    def test_custom_model_mode_preserves_label(self) -> None:
        self.assertEqual(classify_label("cardboard", use_category_mapping=False), "Cardboard")

    def test_color_lookup_returns_bgr_tuple(self) -> None:
        color = get_category_color_bgr("Plastic")
        self.assertEqual(len(color), 3)
        self.assertEqual(get_category_color_bgr("Unknown"), get_category_color_bgr("Other"))


if __name__ == "__main__":
    unittest.main()
