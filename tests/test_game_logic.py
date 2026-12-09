import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import app
from diff_vision import DifferenceBox


APP_FILE = Path(__file__).resolve().parents[1] / "app.py"
GAME_PREFIX = "difference_game_diff_01"


def _click_event(x: float, y: float, event_time: float) -> dict[str, float]:
    return {
        "x": x,
        "y": y,
        "width": 50.0,
        "height": 50.0,
        "unix_time": event_time,
    }


@pytest.fixture
def game_state(monkeypatch):
    state = {
        f"{GAME_PREFIX}_started_at": 100.0,
        f"{GAME_PREFIX}_found": set(),
        f"{GAME_PREFIX}_feedback": ("info", "초기 상태"),
        f"{GAME_PREFIX}_last_clicks": {},
    }
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=state))
    monkeypatch.setattr(
        app,
        "time",
        SimpleNamespace(monotonic=lambda: 101.0),
    )
    return state


def test_component_click_coordinates_scale_to_original_image():
    point_x, point_y, signature = app._component_click_point(
        _click_event(15.0, 25.0, 3.0),
        image_width=100,
        image_height=100,
    )

    assert (point_x, point_y) == (30, 50)
    assert signature == (3.0, 15.0, 25.0)


def test_correct_click_increments_found_count(game_state):
    app._process_game_clicks(
        "diff_01",
        (DifferenceBox(20, 40, 20, 20),),
        100,
        100,
        _click_event(15.0, 25.0, 3.0),
        None,
    )

    assert game_state[f"{GAME_PREFIX}_found"] == {0}
    assert game_state[f"{GAME_PREFIX}_feedback"] == (
        "success",
        "정답입니다! 1개를 찾았습니다.",
    )


def test_wrong_click_does_not_increment_found_count(game_state):
    app._process_game_clicks(
        "diff_01",
        (DifferenceBox(20, 40, 20, 20),),
        100,
        100,
        _click_event(2.0, 2.0, 3.0),
        None,
    )

    assert game_state[f"{GAME_PREFIX}_found"] == set()
    assert game_state[f"{GAME_PREFIX}_feedback"] == (
        "error",
        "다른 곳입니다. 남은 시간 동안 계속 찾아보세요.",
    )


def test_repeated_correct_area_is_not_counted_twice(game_state):
    game_state[f"{GAME_PREFIX}_found"] = {0}
    app._process_game_clicks(
        "diff_01",
        (DifferenceBox(20, 40, 20, 20),),
        100,
        100,
        _click_event(15.0, 25.0, 4.0),
        None,
    )

    assert game_state[f"{GAME_PREFIX}_found"] == {0}
    assert game_state[f"{GAME_PREFIX}_feedback"] == (
        "info",
        "이미 찾은 차이입니다. 다른 곳을 찾아보세요.",
    )


def test_click_after_timeout_is_ignored(game_state, monkeypatch):
    game_state[f"{GAME_PREFIX}_found"] = {0}
    game_state[f"{GAME_PREFIX}_feedback"] = ("info", "기존 피드백")
    monkeypatch.setattr(
        app,
        "time",
        SimpleNamespace(monotonic=lambda: 160.0),
    )

    app._process_game_clicks(
        "diff_01",
        (DifferenceBox(20, 40, 20, 20),),
        100,
        100,
        _click_event(15.0, 25.0, 4.0),
        None,
    )

    assert game_state[f"{GAME_PREFIX}_found"] == {0}
    assert game_state[f"{GAME_PREFIX}_feedback"] == ("info", "기존 피드백")


def test_timeout_shows_remaining_count_and_disables_click_component():
    app_test = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    started_key = f"{GAME_PREFIX}_started_at"
    found_key = f"{GAME_PREFIX}_found"
    app_test.session_state[started_key] = time.monotonic() - 61
    app_test.session_state[found_key] = {0, 1}

    app_test.run()

    assert any(
        metric.label == "남은 시간" and metric.value == "0초"
        for metric in app_test.metric
    )
    assert any(
        item.value == "찾은 차이: 2 / 5"
        for item in app_test.markdown
    )
    assert any(
        item.value == "시간이 끝났습니다. 3개가 남았습니다."
        for item in app_test.warning
    )
    assert not app_test.get("unknown")
    assert not app_test.exception


def test_restart_resets_found_count_and_starts_new_timer():
    app_test = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    started_key = f"{GAME_PREFIX}_started_at"
    found_key = f"{GAME_PREFIX}_found"
    generation_key = f"{GAME_PREFIX}_generation"
    app_test.session_state[started_key] = time.monotonic() - 20
    app_test.session_state[found_key] = {0}
    app_test.run()
    previous_started_at = app_test.session_state[started_key]

    app_test.button(key=f"{GAME_PREFIX}_start").click().run()

    assert app_test.session_state[started_key] > previous_started_at
    assert app_test.session_state[found_key] == set()
    assert app_test.session_state[generation_key] == 1
    assert not app_test.exception
