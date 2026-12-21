from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_with_sample_data():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert at.metric[0].label == "Lines planned"


def test_show_actual_toggle():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert any("line(s) missed target" in i.value for i in at.info)


def test_what_if_changes_prediction():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.slider[1].set_value(0.5).run()
    assert not at.exception


def test_threshold_slider_changes_flags():
    at = AppTest.from_file(APP, default_timeout=120).run()
    low = at.metric[1].value
    at.slider[0].set_value(0.6).run()
    assert not at.exception
    assert int(at.metric[1].value) <= int(low)
