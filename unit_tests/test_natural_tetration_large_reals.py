import sys
import pytest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from natural_tetration import compute_natural_tetration_via_kneser_method


@pytest.mark.parametrize(
    ("height", "expected_result"),
    [
        pytest.param(3.4, 5.16085741132e37, id="height_3.4"),
        pytest.param(3.5, 6.15009428536e77, id="height_3.5"),
        pytest.param(3.55, 2.19322017316e120, id="height_3.55"),
        pytest.param(3.6, 1.75210747692e198, id="height_3.6"),
        pytest.param(3.625, 3.57308855564e261, id="height_3.625"),
        pytest.param(3.63, 1.36704775422e277, id="height_3.63"),
        pytest.param(3.635, 7.89465472085e293, id="height_3.635"),
        pytest.param(3.638, 3.66267401558e304, id="height_3.638"),
        pytest.param(3.639, 1.68374142359e308, id="height_3.639"),
    ],
)
def test_natural_tetration_for_very_large_floats(
    height: float,
    expected_result: float,
) -> None:

    actual_result = compute_natural_tetration_via_kneser_method(height)

    assert actual_result == pytest.approx(
        expected_result,
        rel=1e-9,
        abs=0.0,
    )