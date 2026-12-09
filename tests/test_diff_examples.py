import csv

import pytest

from coin_data import DIFF_DATA_DIR, decode_image
from diff_vision import DifferenceBox, align_and_detect_differences


def _load_diff_answers() -> dict[str, dict[str, str]]:
    with (DIFF_DATA_DIR / "answers.csv").open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as answer_file:
        return {
            row["pair"]: row
            for row in csv.DictReader(answer_file)
        }


def _intersection_over_union(first: DifferenceBox, second: DifferenceBox) -> float:
    intersection_width = max(
        0,
        min(first.x + first.width, second.x + second.width)
        - max(first.x, second.x),
    )
    intersection_height = max(
        0,
        min(first.y + first.height, second.y + second.height)
        - max(first.y, second.y),
    )
    intersection_area = intersection_width * intersection_height
    union_area = (
        first.width * first.height
        + second.width * second.height
        - intersection_area
    )
    return intersection_area / union_area


_DIFF_ANSWERS = _load_diff_answers()


def test_answer_csv_contains_both_difference_pairs():
    assert set(_DIFF_ANSWERS) == {"diff_01", "diff_02"}


@pytest.mark.parametrize("pair_name", sorted(_DIFF_ANSWERS))
def test_detected_difference_boxes_match_answer(pair_name):
    answer = _DIFF_ANSWERS[pair_name]
    expected_boxes = tuple(
        DifferenceBox(*map(int, values.split(",")))
        for values in answer["boxes"].split(";")
    )
    image_a = decode_image(
        (DIFF_DATA_DIR / f"{pair_name}_a.png").read_bytes(),
        source=f"{pair_name} A 사진",
    )
    image_b = decode_image(
        (DIFF_DATA_DIR / f"{pair_name}_b.png").read_bytes(),
        source=f"{pair_name} B 사진",
    )

    result = align_and_detect_differences(image_a, image_b)

    assert len(expected_boxes) == int(answer["n_diff"])
    assert len(result.boxes) == len(expected_boxes)
    unmatched_indices = set(range(len(result.boxes)))
    for expected_box in expected_boxes:
        best_index = max(
            unmatched_indices,
            key=lambda index: _intersection_over_union(
                expected_box,
                result.boxes[index],
            ),
        )
        assert _intersection_over_union(
            expected_box,
            result.boxes[best_index],
        ) >= 0.88
        unmatched_indices.remove(best_index)
