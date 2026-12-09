from math import ceil, isfinite
import time

import cv2
import numpy as np
import streamlit as st
from numpy.typing import NDArray
from streamlit_image_coordinates import streamlit_image_coordinates

from coin_data import COIN_DATA_DIR, DIFF_DATA_DIR, decode_image, load_coin_answers
from coin_vision import (
    CalibrationRequiredError,
    CoinCandidate,
    CoinRecognition,
    calibrate_pixels_per_mm,
    classify_coin_candidates,
    detect_coin_candidates,
    draw_coin_candidates,
    draw_coin_classifications,
)
from diff_vision import DifferenceBox, align_and_detect_differences


REFERENCE_DIAMETERS: tuple[tuple[str, float], ...] = (
    ("10원 현행형 (18.0mm)", 18.0),
    ("10원 구형 (22.86mm)", 22.86),
    ("50원 (21.6mm)", 21.6),
    ("100원 (24.0mm)", 24.0),
    ("500원 (26.5mm)", 26.5),
)
_GAME_DURATION_SECONDS = 60


def main() -> None:
    st.set_page_config(page_title="한국 동전 앱", page_icon="🪙")
    st.title("한국 동전 앱")
    coin_tab, difference_tab = st.tabs(("동전 금액 인식", "틀린 그림 찾기"))
    with coin_tab:
        _render_coin_tab()
    with difference_tab:
        _render_difference_tab()


def _render_coin_tab() -> None:
    st.write("사진에서 10원·50원·100원·500원 동전을 찾고 합계를 계산합니다.")
    st.info("사진은 이 로컬 앱의 메모리에서만 처리하며 저장하거나 외부로 전송하지 않습니다.")

    input_method = st.radio(
        "사진 입력 방법",
        ("예제 사진", "사진 업로드", "카메라 촬영"),
        horizontal=True,
    )
    try:
        image_bgr, source_name = _read_selected_image(input_method)
    except ValueError as error:
        st.error(f"사진을 읽을 수 없습니다: {error}")
        return
    if image_bgr is None:
        return

    st.caption(
        f"입력: {source_name} · 이미지 크기: "
        f"{image_bgr.shape[1]}×{image_bgr.shape[0]}"
    )

    candidates = detect_coin_candidates(image_bgr)
    if not candidates:
        st.warning(
            "동전 후보를 찾지 못했습니다. 더 밝고 동전이 잘 보이는 사진을 사용해 주세요."
        )
        st.image(cv2_to_rgb(image_bgr), caption="입력 사진")
        return

    try:
        recognition = classify_coin_candidates(image_bgr, candidates)
    except CalibrationRequiredError:
        recognition = _render_calibration_form(image_bgr, candidates)
        if recognition is None:
            return
    except ValueError as error:
        st.error(f"분석할 수 없습니다: {error}")
        return

    _render_recognition(image_bgr, candidates, recognition)


def _render_difference_tab() -> None:
    pair_paths = sorted(DIFF_DATA_DIR.glob("*_a.png"))
    pair_names = tuple(
        pair_path.stem[:-2]
        for pair_path in pair_paths
        if (DIFF_DATA_DIR / f"{pair_path.stem[:-2]}_b.png").is_file()
    )
    if not pair_names:
        st.error("틀린 그림 찾기 예제 쌍을 찾을 수 없습니다.")
        return

    st.write("두 사진의 다른 곳을 60초 안에 클릭해 찾아보세요.")
    selected_pair = st.selectbox("예제 쌍", pair_names, key="diff_pair")
    try:
        image_a = decode_image(
            (DIFF_DATA_DIR / f"{selected_pair}_a.png").read_bytes(),
            source=f"{selected_pair} A 사진",
        )
        image_b = decode_image(
            (DIFF_DATA_DIR / f"{selected_pair}_b.png").read_bytes(),
            source=f"{selected_pair} B 사진",
        )
    except OSError as error:
        st.error(f"예제 사진을 읽을 수 없습니다: {error}")
        return
    except ValueError as error:
        st.error(f"예제 사진을 디코딩할 수 없습니다: {error}")
        return

    try:
        result = align_and_detect_differences(image_a, image_b)
    except ValueError as error:
        st.error(f"사진 정렬 또는 차이 검출에 실패했습니다: {error}")
        return
    if not result.boxes:
        st.error("차이 영역을 찾지 못했습니다.")
        return

    st.caption("B 사진은 자동 정렬되어 A 사진과 같은 위치를 기준으로 클릭합니다.")
    _render_difference_game(
        selected_pair,
        cv2_to_rgb(image_a),
        cv2_to_rgb(result.aligned_image_bgr),
        result.boxes,
    )


@st.fragment(run_every="1s")
def _render_difference_game(
    pair_name: str,
    image_a_rgb: NDArray[np.uint8],
    image_b_rgb: NDArray[np.uint8],
    boxes: tuple[DifferenceBox, ...],
) -> None:
    state_prefix = f"difference_game_{pair_name}"
    started_key = f"{state_prefix}_started_at"
    found_key = f"{state_prefix}_found"
    feedback_key = f"{state_prefix}_feedback"
    generation_key = f"{state_prefix}_generation"
    last_clicks_key = f"{state_prefix}_last_clicks"

    if started_key not in st.session_state:
        st.session_state[started_key] = None
    if found_key not in st.session_state:
        st.session_state[found_key] = set()
    if generation_key not in st.session_state:
        st.session_state[generation_key] = 0
    if last_clicks_key not in st.session_state:
        st.session_state[last_clicks_key] = {}

    if st.button("게임 시작 / 다시 시작", key=f"{state_prefix}_start"):
        st.session_state[generation_key] += 1
        st.session_state[started_key] = time.monotonic()
        st.session_state[found_key] = set()
        st.session_state[feedback_key] = ("info", "게임이 시작됐습니다.")
        st.session_state[last_clicks_key] = {}

    started_at = st.session_state[started_key]
    found_indices: set[int] = st.session_state[found_key]
    is_complete = len(found_indices) == len(boxes)
    elapsed = 0 if started_at is None else time.monotonic() - started_at
    remaining = max(0, ceil(_GAME_DURATION_SECONDS - elapsed))
    can_click = started_at is not None and remaining > 0 and not is_complete

    image_a_click: object = None
    image_b_click: object = None
    columns = st.columns(2)
    if can_click:
        component_suffix = str(st.session_state[generation_key])
        with columns[0]:
            st.markdown("**A 사진**")
            image_a_click = streamlit_image_coordinates(
                image_a_rgb,
                width="stretch",
                key=f"{state_prefix}_a_{component_suffix}",
                cursor="crosshair",
            )
        with columns[1]:
            st.markdown("**정렬된 B 사진**")
            image_b_click = streamlit_image_coordinates(
                image_b_rgb,
                width="stretch",
                key=f"{state_prefix}_b_{component_suffix}",
                cursor="crosshair",
            )
    else:
        with columns[0]:
            st.markdown("**A 사진**")
            st.image(image_a_rgb, width="stretch")
        with columns[1]:
            st.markdown("**정렬된 B 사진**")
            st.image(image_b_rgb, width="stretch")

    if can_click:
        _process_game_clicks(
            pair_name,
            boxes,
            image_a_rgb.shape[1],
            image_a_rgb.shape[0],
            image_a_click,
            image_b_click,
        )

    started_at = st.session_state[started_key]
    found_indices = st.session_state[found_key]
    is_complete = len(found_indices) == len(boxes)
    elapsed = 0 if started_at is None else time.monotonic() - started_at
    remaining = max(0, ceil(_GAME_DURATION_SECONDS - elapsed))
    st.progress(remaining / _GAME_DURATION_SECONDS)
    st.metric("남은 시간", f"{remaining}초")
    st.write(f"찾은 차이: {len(found_indices)} / {len(boxes)}")

    feedback = st.session_state.get(feedback_key)
    if feedback is not None:
        level, message = feedback
        if level == "success":
            st.success(message)
        elif level == "error":
            st.error(message)
        else:
            st.info(message)

    if is_complete:
        st.success("모든 차이를 찾았습니다!")
    elif started_at is not None and remaining == 0:
        st.warning(f"시간이 끝났습니다. {len(boxes) - len(found_indices)}개가 남았습니다.")
    elif started_at is None:
        st.info("시작 버튼을 누르면 60초 타이머가 시작됩니다.")


def _process_game_clicks(
    pair_name: str,
    boxes: tuple[DifferenceBox, ...],
    image_width: int,
    image_height: int,
    image_a_click: object,
    image_b_click: object,
) -> None:
    state_prefix = f"difference_game_{pair_name}"
    started_at = st.session_state[f"{state_prefix}_started_at"]
    if started_at is None or time.monotonic() - started_at >= _GAME_DURATION_SECONDS:
        return

    found_key = f"{state_prefix}_found"
    feedback_key = f"{state_prefix}_feedback"
    last_clicks_key = f"{state_prefix}_last_clicks"
    found_indices: set[int] = st.session_state[found_key]
    last_clicks: dict[str, tuple[float, float, float]] = st.session_state[
        last_clicks_key
    ]

    for side, event in (("A", image_a_click), ("B", image_b_click)):
        if event is None:
            continue
        try:
            point_x, point_y, signature = _component_click_point(
                event,
                image_width,
                image_height,
            )
        except ValueError as error:
            st.session_state[feedback_key] = (
                "error",
                f"클릭 좌표를 읽을 수 없습니다: {error}",
            )
            continue
        if last_clicks.get(side) == signature:
            continue
        last_clicks[side] = signature

        matched_index = next(
            (
                index
                for index, box in enumerate(boxes)
                if box.contains(point_x, point_y)
            ),
            None,
        )
        if matched_index is None:
            st.session_state[feedback_key] = (
                "error",
                "다른 곳입니다. 남은 시간 동안 계속 찾아보세요.",
            )
        elif matched_index in found_indices:
            st.session_state[feedback_key] = (
                "info",
                "이미 찾은 차이입니다. 다른 곳을 찾아보세요.",
            )
        else:
            found_indices.add(matched_index)
            st.session_state[found_key] = found_indices
            st.session_state[feedback_key] = (
                "success",
                f"정답입니다! {len(found_indices)}개를 찾았습니다.",
            )


def _component_click_point(
    event: object,
    image_width: int,
    image_height: int,
) -> tuple[int, int, tuple[float, float, float]]:
    if not isinstance(event, dict):
        raise ValueError("클릭 이벤트 자료 형식이 올바르지 않습니다.")
    try:
        x = float(event["x"])
        y = float(event["y"])
        display_width = float(event["width"])
        display_height = float(event["height"])
        event_time = float(event["unix_time"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("좌표 또는 표시 크기가 없습니다.") from error

    values = (x, y, display_width, display_height, event_time)
    if not all(isfinite(value) for value in values):
        raise ValueError("클릭 이벤트에 유효하지 않은 숫자가 있습니다.")
    if display_width <= 0 or display_height <= 0:
        raise ValueError("표시된 사진의 크기가 올바르지 않습니다.")

    point_x = round(x * image_width / display_width)
    point_y = round(y * image_height / display_height)
    point_x = min(max(point_x, 0), image_width - 1)
    point_y = min(max(point_y, 0), image_height - 1)
    return point_x, point_y, (event_time, x, y)


def _read_selected_image(
    input_method: str,
) -> tuple[NDArray[np.uint8] | None, str]:
    if input_method == "예제 사진":
        answers = load_coin_answers(COIN_DATA_DIR / "answers.csv")
        selected_filename = st.selectbox(
            "예제 선택",
            tuple(answer.filename for answer in answers),
        )
        image_path = COIN_DATA_DIR / selected_filename
        try:
            image_bytes = image_path.read_bytes()
        except OSError as error:
            st.error(f"예제 사진을 읽을 수 없습니다: {error}")
            return None, selected_filename
        return decode_image(image_bytes, source=selected_filename), selected_filename

    if input_method == "사진 업로드":
        uploaded_image = st.file_uploader(
            "사진 파일 선택",
            type=("png", "jpg", "jpeg"),
        )
        if uploaded_image is None:
            st.info("분석할 사진을 업로드해 주세요.")
            return None, ""
        return (
            decode_image(uploaded_image.getvalue(), source="업로드한 사진"),
            uploaded_image.name,
        )

    camera_image = st.camera_input("동전 사진 촬영")
    if camera_image is None:
        st.info("카메라로 동전 사진을 촬영해 주세요.")
        return None, ""
    return (
        decode_image(camera_image.getvalue(), source="카메라 사진"),
        "카메라 사진",
    )


def _render_calibration_form(
    image_bgr: NDArray[np.uint8],
    candidates: tuple[CoinCandidate, ...],
) -> CoinRecognition | None:
    st.warning(
        "숫자 표기를 읽지 못했습니다. 사진 안의 종류를 아는 동전 하나를 기준으로 크기를 보정해 주세요."
    )
    st.image(
        cv2_to_rgb(draw_coin_candidates(image_bgr, candidates, show_indices=True)),
        caption="기준 동전 후보 번호",
    )

    with st.form("coin_calibration"):
        reference_index = st.selectbox(
            "기준 동전 후보",
            range(len(candidates)),
            format_func=lambda index: (
                f"{index + 1}번 · 중심 ({candidates[index].center_x}, "
                f"{candidates[index].center_y})"
            ),
        )
        reference_type = st.selectbox(
            "기준 동전 종류",
            REFERENCE_DIAMETERS,
            format_func=lambda item: item[0],
        )
        submitted = st.form_submit_button("크기 보정 후 분석")

    if not submitted:
        return None

    pixels_per_mm = calibrate_pixels_per_mm(
        candidates[reference_index],
        reference_type[1],
    )
    try:
        recognition = classify_coin_candidates(
            image_bgr,
            candidates,
            pixels_per_mm=pixels_per_mm,
        )
    except ValueError as error:
        st.error(f"보정한 사진을 분석할 수 없습니다: {error}")
        return None

    st.caption(f"보정값: {pixels_per_mm:.2f} 픽셀/mm")
    return recognition


def _render_recognition(
    image_bgr: NDArray[np.uint8],
    candidates: tuple[CoinCandidate, ...],
    recognition: CoinRecognition,
) -> None:
    if any(coin.method == "calibrated_diameter" for coin in recognition.coins):
        st.warning(
            "크기 보정으로 분류한 결과입니다. "
            "사진의 기울기·가림에 따라 실제 동전 종류와 다를 수 있습니다."
        )

    preview = draw_coin_classifications(image_bgr, recognition)
    st.image(cv2_to_rgb(preview), caption="검출 위치와 동전 종류")

    counts = recognition.counts
    st.subheader("분석 결과")
    columns = st.columns(4)
    for column, denomination, count in zip(
        columns,
        (10, 50, 100, 500),
        (counts.n_10, counts.n_50, counts.n_100, counts.n_500),
        strict=True,
    ):
        column.metric(f"{denomination}원", count)

    total_columns = st.columns(2)
    total_columns[0].metric("동전 개수", counts.total_count)
    total_columns[1].metric("합계 금액", f"{counts.total_won:,}원")
    st.caption(f"검출 후보 {len(candidates)}개 · 분류된 동전 {len(recognition.coins)}개")


def cv2_to_rgb(image_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    main()
