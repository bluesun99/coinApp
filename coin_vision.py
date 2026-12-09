from dataclasses import dataclass
from math import isfinite
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from coin_data import CoinCounts


CoinDenomination = Literal[10, 50, 100, 500]

COIN_DIAMETERS_MM: dict[CoinDenomination, float] = {
    10: 18.0,
    50: 21.6,
    100: 24.0,
    500: 26.5,
}
OLD_TEN_WON_DIAMETER_MM = 22.86
_COPPER_SATURATION_THRESHOLD = 60
_FIRST_DIGIT_WIDTH_THRESHOLD = 0.955


@dataclass(frozen=True, slots=True)
class CoinCandidate:
    center_x: int
    center_y: int
    radius: int


@dataclass(frozen=True, slots=True)
class ClassifiedCoin:
    candidate: CoinCandidate
    denomination: CoinDenomination
    method: Literal["printed_digits", "calibrated_diameter"]


@dataclass(frozen=True, slots=True)
class CoinRecognition:
    coins: tuple[ClassifiedCoin, ...]

    @property
    def counts(self) -> CoinCounts:
        denominations = [coin.denomination for coin in self.coins]
        return CoinCounts(
            n_10=denominations.count(10),
            n_50=denominations.count(50),
            n_100=denominations.count(100),
            n_500=denominations.count(500),
        )


class CalibrationRequiredError(ValueError):
    pass


def detect_coin_candidates(image_bgr: NDArray[np.uint8]) -> tuple[CoinCandidate, ...]:
    if image_bgr.size == 0:
        raise ValueError("입력 이미지가 비어 있습니다.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("입력 이미지는 3채널 BGR 이미지여야 합니다.")

    height, width = image_bgr.shape[:2]
    short_side = min(height, width)
    min_radius = max(1, round(short_side * 0.061))
    max_radius = max(min_radius, round(short_side * 0.15))
    min_center_distance = max(1, round(short_side * 0.144))

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        smoothed,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_center_distance,
        param1=100,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return ()

    candidates = (
        CoinCandidate(
            center_x=round(float(circle[0])),
            center_y=round(float(circle[1])),
            radius=round(float(circle[2])),
        )
        for circle in circles[0]
    )
    return tuple(sorted(candidates, key=lambda item: (item.center_y, item.center_x)))


def calibrate_pixels_per_mm(
    reference_candidate: CoinCandidate,
    reference_diameter_mm: float,
) -> float:
    if reference_candidate.radius <= 0:
        raise ValueError("기준 동전 반지름은 0보다 커야 합니다.")
    if not isfinite(reference_diameter_mm) or reference_diameter_mm <= 0:
        raise ValueError("기준 동전 지름은 0보다 큰 유한한 값이어야 합니다.")

    return 2 * reference_candidate.radius / reference_diameter_mm


def classify_coin_candidates(
    image_bgr: NDArray[np.uint8],
    candidates: tuple[CoinCandidate, ...],
    *,
    pixels_per_mm: float | None = None,
) -> CoinRecognition:
    if image_bgr.size == 0:
        raise ValueError("입력 이미지가 비어 있습니다.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("입력 이미지는 3채널 BGR 이미지여야 합니다.")
    if pixels_per_mm is not None and (
        not isfinite(pixels_per_mm) or pixels_per_mm <= 0
    ):
        raise ValueError("픽셀/mm 보정값은 0보다 큰 유한한 값이어야 합니다.")

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    classified: list[ClassifiedCoin] = []

    for candidate in candidates:
        denomination = _read_printed_denomination(gray, hsv, candidate)
        if denomination is not None:
            classified.append(
                ClassifiedCoin(candidate, denomination, "printed_digits")
            )
            continue

        if pixels_per_mm is None:
            raise CalibrationRequiredError(
                "동전 숫자를 읽지 못했습니다. 기준 동전 종류를 선택해 크기 보정을 해 주세요."
            )

        denomination = _classify_by_diameter(hsv, candidate, pixels_per_mm)
        classified.append(
            ClassifiedCoin(candidate, denomination, "calibrated_diameter")
        )

    return CoinRecognition(tuple(classified))


def _read_printed_denomination(
    gray: NDArray[np.uint8],
    hsv: NDArray[np.uint8],
    candidate: CoinCandidate,
) -> CoinDenomination | None:
    radius = candidate.radius
    if radius <= 0:
        return None

    roi_radius = max(1, round(radius * 0.62))
    x_start = max(0, candidate.center_x - roi_radius)
    x_end = min(gray.shape[1], candidate.center_x + roi_radius + 1)
    y_start = max(0, candidate.center_y - roi_radius)
    y_end = min(gray.shape[0], candidate.center_y + roi_radius + 1)
    gray_roi = gray[y_start:y_end, x_start:x_end]
    if gray_roi.size == 0:
        return None

    _, binary = cv2.threshold(
        gray_roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    minimum_width = max(1, round(radius * 0.18))
    minimum_height = max(1, round(radius * 0.28))
    minimum_area = max(5, round(radius * radius * 0.045))
    glyphs = sorted(
        (
            (int(stats[index, cv2.CC_STAT_LEFT]),
             int(stats[index, cv2.CC_STAT_WIDTH]),
             int(stats[index, cv2.CC_STAT_HEIGHT]))
            for index in range(1, component_count)
            if stats[index, cv2.CC_STAT_WIDTH] >= minimum_width
            and stats[index, cv2.CC_STAT_HEIGHT] >= minimum_height
            and stats[index, cv2.CC_STAT_AREA] >= minimum_area
        ),
        key=lambda glyph: glyph[0],
    )
    if len(glyphs) not in (2, 3):
        return None

    heights = [height for _, _, height in glyphs]
    if max(heights) / min(heights) > 1.3:
        return None

    copper = _is_copper_coin(hsv, candidate)
    if len(glyphs) == 2:
        return 10 if copper else 50
    if copper:
        return None

    first_width = glyphs[0][1]
    other_width = sum(width for _, width, _ in glyphs[1:]) / 2
    width_ratio = first_width / other_width
    if abs(width_ratio - _FIRST_DIGIT_WIDTH_THRESHOLD) < 0.015:
        return None
    return 100 if width_ratio < _FIRST_DIGIT_WIDTH_THRESHOLD else 500


def _is_copper_coin(
    hsv: NDArray[np.uint8],
    candidate: CoinCandidate,
) -> bool:
    radius = max(1, round(candidate.radius * 0.32))
    x_start = max(0, candidate.center_x - radius)
    x_end = min(hsv.shape[1], candidate.center_x + radius + 1)
    y_start = max(0, candidate.center_y - radius)
    y_end = min(hsv.shape[0], candidate.center_y + radius + 1)
    saturation = hsv[y_start:y_end, x_start:x_end, 1]
    if saturation.size == 0:
        return False

    y_coords, x_coords = np.ogrid[y_start:y_end, x_start:x_end]
    mask = (
        (x_coords - candidate.center_x) ** 2
        + (y_coords - candidate.center_y) ** 2
        <= radius * radius
    )
    return float(np.median(saturation[mask])) > _COPPER_SATURATION_THRESHOLD


def _classify_by_diameter(
    hsv: NDArray[np.uint8],
    candidate: CoinCandidate,
    pixels_per_mm: float,
) -> CoinDenomination:
    if _is_copper_coin(hsv, candidate):
        return 10

    measured_diameter_mm = 2 * candidate.radius / pixels_per_mm
    return min(
        (50, 100, 500),
        key=lambda denomination: abs(
            measured_diameter_mm - COIN_DIAMETERS_MM[denomination]
        ),
    )


def draw_coin_candidates(
    image_bgr: NDArray[np.uint8],
    candidates: tuple[CoinCandidate, ...],
    *,
    show_indices: bool = False,
) -> NDArray[np.uint8]:
    preview = image_bgr.copy()
    for index, candidate in enumerate(candidates, start=1):
        center = (candidate.center_x, candidate.center_y)
        cv2.circle(preview, center, candidate.radius, (0, 255, 0), 3)
        cv2.circle(preview, center, 4, (0, 0, 255), -1)
        if show_indices:
            cv2.putText(
                preview,
                str(index),
                (candidate.center_x - 12, candidate.center_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
    return preview


def draw_coin_classifications(
    image_bgr: NDArray[np.uint8],
    recognition: CoinRecognition,
) -> NDArray[np.uint8]:
    preview = draw_coin_candidates(
        image_bgr,
        tuple(coin.candidate for coin in recognition.coins),
    )
    for coin in recognition.coins:
        candidate = coin.candidate
        label = str(coin.denomination)
        origin = (candidate.center_x - candidate.radius // 3, candidate.center_y + 10)
        cv2.putText(
            preview,
            label,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            label,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return preview
