"""Geometry and palm-facing regression tests. No camera or model required."""

from math import cos, radians, sin

import pytest

from finger_counter import config
from finger_counter.datatypes import HandResult
from finger_counter.finger_logic import evaluate, fingers_raised


# Approximate wrist-relative skeletons from the reported examples. Depth is
# synthetic because the screenshot only shows the image-plane joints.
OPEN = [
    (0, 0),
    (-79, -11), (-163, -42), (-233, -61), (-293, -63),
    (-138, -182), (-188, -253), (-218, -301), (-240, -344),
    (-88, -210), (-111, -303), (-125, -366), (-138, -416),
    (-34, -211), (-43, -302), (-50, -359), (-60, -409),
    (23, -197), (50, -267), (70, -313), (84, -356),
]
PEACE = [
    (0, 0),
    (-58, -18), (-105, -74), (-88, -116), (-37, -125),
    (-89, -210), (-111, -297), (-126, -359), (-139, -401),
    (-31, -214), (-11, -307), (3, -367), (14, -416),
    (18, -193), (7, -212), (-11, -147), (-19, -101),
    (60, -159), (38, -153), (14, -106), (1, -70),
]
OTHER_PALM = [
    (0, 0),
    (79, -11), (154, -48), (220, -79), (282, -90),
    (95, -193), (128, -276), (147, -329), (160, -378),
    (36, -215), (44, -317), (47, -386), (50, -433),
    (-18, -207), (-27, -303), (-33, -363), (-37, -414),
    (-69, -177), (-113, -246), (-145, -284), (-172, -319),
]
FIST = [
    (0, 0), *PEACE[1:5],
    (-89, -210), (-92, -225), (-83, -158), (-72, -94),
    (-31, -214), (-35, -223), (-31, -153), (-23, -90),
    *PEACE[13:],
]


def _hand(points, depth_errors=(), angle=0, side="Left", width=1280, height=720):
    a = radians(angle)
    image, world = [], []
    for i, (x, y) in enumerate(points):
        u, v = x * cos(a) - y * sin(a), x * sin(a) + y * cos(a)
        z = 55 if i in depth_errors else 0
        image.append((0.5 + u / (2 * width), 0.5 + v / (2 * height), z / width))
        world.append((u / 2500, v / 2500, z / 2500))
    return HandResult(side, 0.99, image, world, width / height)


@pytest.mark.parametrize("angle", [0, 37, 90, 180, 270])
@pytest.mark.parametrize(
    "points, errors, side, original, expected",
    [
        (OPEN, (6, 10, 14, 18), "Right", 1, list(config.FINGER_NAMES)),
        (PEACE, (6, 10), "Right", 0, ["Index", "Middle"]),
        (OTHER_PALM, (2, 6, 10), "Left", 2, list(config.FINGER_NAMES)),
        (FIST, (), "Left", 0, []),
    ],
)
def test_projected_recovery(points, errors, side, original, expected, angle):
    """Reproduce the undercounts with depth noise and recover only visible fingers."""
    hand = _hand(points, errors, angle, side)
    assert sum(fingers_raised(hand.world_landmarks).values()) == original
    state = evaluate(hand)
    assert state.handedness == side
    assert state.raised_names == expected


@pytest.mark.parametrize("tilt", [0, 48, 90, 135, 180])
@pytest.mark.parametrize("points,count", [(OPEN, 5), (PEACE, 2), (FIST, 0)])
def test_world_geometry_survives_tilting_and_turning_over(points, count, tilt):
    """A rigid 3D rotation preserves the count even with a poor projection."""
    a = radians(tilt)
    world = [(x / 2500, y * cos(a) / 2500, y * sin(a) / 2500) for x, y in points]
    image = [(x + 0.5, y + 0.5, z) for x, y, z in world]
    assert sum(fingers_raised(world).values()) == count
    assert evaluate(HandResult("Right", 1, image, world)).count == count


@pytest.mark.parametrize("width,height", [(640, 480), (1920, 1080), (480, 720)])
def test_missing_world_uses_image_aspect_and_ignores_image_depth(width, height):
    """Image coordinates are measured on equal axes even without metric data."""
    hand = _hand(OTHER_PALM, (2, 6, 10), angle=37, width=width, height=height)
    hand.world_landmarks.clear()
    assert evaluate(hand).count == 5


def test_short_projected_segments_do_not_rescue_a_curl():
    """Some curled fingers appear straight because the bend is in depth."""
    points = FIST.copy()
    points[5:9] = [(0, -210), (0, -255), (0, -275), (0, -296)]
    hand = _hand(points, (6,))
    assert evaluate(hand).count == 0


def test_collapsed_landmarks_do_not_count_as_fingers():
    """Zero-length bones cannot establish extension."""
    assert evaluate(_hand([(0, 0)] * config.LANDMARK_COUNT)).count == 0


@pytest.mark.parametrize("pip_bend,dip_bend", [(25, 0), (0, 35), (40, 0), (0, 50)])
def test_outer_finger_tolerance(pip_bend, dip_bend):
    """Only ring and pinky accept slight bends. Larger curls still fail."""
    points = [(0.0, 0.0, 0.0)] * config.LANDMARK_COUNT
    first = radians(pip_bend)
    second = radians(pip_bend + dip_bend)
    for base, joint, end, tip in config.FINGER_INDICES.values():
        points[base] = (0, 2, 0)
        points[joint] = (0, 3, 0)
        points[end] = (sin(first), 3 + cos(first), 0)
        points[tip] = (sin(first) + sin(second), 3 + cos(first) + cos(second), 0)
    result = fingers_raised(points)
    assert not result["Index"] and not result["Middle"]
    expected = pip_bend <= 25 and dip_bend <= 35
    assert result["Ring"] == result["Pinky"] == expected
