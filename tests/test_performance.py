"""Check optimization invariants without timing assertions tied to one CPU."""

from unittest.mock import Mock

import pytest

import main
from finger_counter import config, hud
from finger_counter.finger_logic import angle


@pytest.mark.parametrize("scale", [0.82, 1.0, 1.5, 2.0])
def test_card_parts_cover_the_panel_at_every_scale(scale: float) -> None:
    """Fractional scaling must leave no gaps or overlap between cached rows."""
    pytest.importorskip("PIL")
    parts = [
        hud._counter_header(scale, 2, 5, False, False, True),
        hud._counter_row(scale, "Left", config.FINGER_NAMES),
        hud._counter_row(scale, "Right", ()),
    ]
    height = sum(color.shape[0] for color, _ in parts)
    assert height == round(config.PANEL_HEIGHT * scale)
    for color, inverse in parts:
        assert color.shape == inverse.shape
        assert color.shape[1] == round(config.PANEL_WIDTH * scale)
        # The vertical centerline of the panel must remain opaque at joins.
        assert inverse[:, color.shape[1] // 2].max() < 255


def test_changing_one_hand_reuses_the_other_row() -> None:
    """Changing the right hand must leave the left hand's cached panel valid."""
    pytest.importorskip("PIL")
    left = hud._counter_row(1.0, "Left", ("Index",))
    right = hud._counter_row(1.0, "Right", ())
    assert hud._counter_row(1.0, "Right", ("Index",)) is not right
    assert hud._counter_row(1.0, "Left", ("Index",)) is left


@pytest.mark.parametrize("backend", ["WIN32", "QT"])
def test_keyboard_events_use_the_active_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Keep both the native Windows and portable event paths usable."""
    window = Mock()
    window.currentUIFramework.return_value = backend
    window.pollKey.return_value = ord("m")
    window.waitKey.return_value = ord("q")
    monkeypatch.setattr(main, "cv2", window)
    if backend == "WIN32":
        assert main._read_key() == ord("m")
        window.waitKey.assert_not_called()
    else:
        assert main._read_key() == ord("q")
        window.waitKey.assert_called_once_with(1)


def test_scalar_angles_keep_three_dimensional_geometry() -> None:
    """Check a straight joint, a depth bend and a degenerate joint."""
    a = (1.0, 2.0, 3.0)
    b = (1.0, 2.0, 4.0)
    assert angle(a, b, (1.0, 2.0, 5.0)) == pytest.approx(180)
    assert angle(a, b, (2.0, 2.0, 5.0)) == pytest.approx(135)
    assert angle(a, a, b) == 0
