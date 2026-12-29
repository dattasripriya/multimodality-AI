"""End-to-end app tests with the real ResNet-50. Need artifacts/model.pt (python train.py)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts/model.pt").exists(), reason="run train.py first")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    return at


def test_app_through_all_input_states(app):
    assert "%" in app.metric[0].value
    app.slider(key="blur").set_value(3.0)
    app.slider(key="noise").set_value(0.15).run()
    assert not app.exception and app.metric
    app.toggle(key="has_img").set_value(False).run()
    assert not app.exception and app.metric                          # clinical only
    app.toggle(key="has_clin").set_value(False).run()
    assert not app.exception and not app.metric                      # nothing: no prediction
    assert "No prediction" in app.warning[0].value
    app.toggle(key="has_img").set_value(True).run()
    assert not app.exception and app.metric                          # image only
