from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


_COLOR_DIFFERENCE_THRESHOLD = 16
_MIN_COMPONENT_AREA = 30
_BOX_PADDING = 2


@dataclass(frozen=True, slots=True)
class DifferenceBox:
    x: int
    y: int
    width: int
    height: int

    def contains(self, point_x: int, point_y: int) -> bool:
        return (
            self.x <= point_x < self.x + self.width
            and self.y <= point_y < self.y + self.height
        )


@dataclass(frozen=True, slots=True)
class DifferenceResult:
    boxes: tuple[DifferenceBox, ...]
    aligned_image_bgr: NDArray[np.uint8]
    difference_mask: NDArray[np.uint8]
    alignment_score: float
    alignment_warp: NDArray[np.float32]


def align_and_detect_differences(
    image_a_bgr: NDArray[np.uint8],
    image_b_bgr: NDArray[np.uint8],
) -> DifferenceResult:
    _validate_bgr_image(image_a_bgr, "A 사진")
    _validate_bgr_image(image_b_bgr, "B 사진")
    if image_a_bgr.shape != image_b_bgr.shape:
        raise ValueError("두 사진의 크기가 같아야 비교할 수 있습니다.")

    gray_a = cv2.cvtColor(image_a_bgr, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b_bgr, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        200,
        1e-7,
    )
    try:
        alignment_score, warp = cv2.findTransformECC(
            gray_a.astype(np.float32) / 255,
            gray_b.astype(np.float32) / 255,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            None,
            5,
        )
    except cv2.error as error:
        raise ValueError(
            "두 사진을 정렬하지 못했습니다. 장면이 비슷하고 선명한 사진인지 확인해 주세요."
        ) from error

    height, width = image_a_bgr.shape[:2]
    aligned_image_bgr = cv2.warpAffine(
        image_b_bgr,
        warp,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_mask = cv2.warpAffine(
        np.full((height, width), 255, dtype=np.uint8),
        warp,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )

    color_difference = cv2.absdiff(image_a_bgr, aligned_image_bgr).max(axis=2)
    _, difference_mask = cv2.threshold(
        color_difference,
        _COLOR_DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )
    difference_mask = cv2.bitwise_and(difference_mask, valid_mask)
    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    boxes = _extract_difference_boxes(difference_mask)
    return DifferenceResult(
        boxes=boxes,
        aligned_image_bgr=aligned_image_bgr,
        difference_mask=difference_mask,
        alignment_score=float(alignment_score),
        alignment_warp=warp,
    )


def draw_difference_boxes(
    image_bgr: NDArray[np.uint8],
    boxes: tuple[DifferenceBox, ...],
) -> NDArray[np.uint8]:
    preview = image_bgr.copy()
    for index, box in enumerate(boxes, start=1):
        top_left = (box.x, box.y)
        bottom_right = (box.x + box.width - 1, box.y + box.height - 1)
        cv2.rectangle(preview, top_left, bottom_right, (0, 0, 255), 2)
        cv2.putText(
            preview,
            str(index),
            (box.x, max(20, box.y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return preview


def _extract_difference_boxes(
    difference_mask: NDArray[np.uint8],
) -> tuple[DifferenceBox, ...]:
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        difference_mask,
        connectivity=8,
    )
    height, width = difference_mask.shape
    boxes: list[DifferenceBox] = []

    for index in range(1, component_count):
        x, y, component_width, component_height, area = (
            int(value) for value in stats[index]
        )
        if area < _MIN_COMPONENT_AREA:
            continue

        left = max(0, x - _BOX_PADDING)
        top = max(0, y - _BOX_PADDING)
        right = min(width, x + component_width + _BOX_PADDING)
        bottom = min(height, y + component_height + _BOX_PADDING)
        boxes.append(
            DifferenceBox(
                x=left,
                y=top,
                width=right - left,
                height=bottom - top,
            )
        )

    return tuple(sorted(boxes, key=lambda box: (box.y, box.x)))


def _validate_bgr_image(image_bgr: NDArray[np.uint8], source: str) -> None:
    if image_bgr.size == 0:
        raise ValueError(f"{source} 데이터가 비어 있습니다.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"{source}는 3채널 BGR 이미지여야 합니다.")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"{source} 픽셀 형식은 uint8이어야 합니다.")
