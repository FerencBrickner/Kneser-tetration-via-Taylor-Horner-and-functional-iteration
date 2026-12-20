import sys
import pytest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from natural_tetration import compute_natural_tetration_via_kneser_method


@pytest.mark.parametrize(
    "height",
    [
        pytest.param(3.64, id="height_3.64"),
        pytest.param(3.65, id="height_3.65"),
        pytest.param(3.7, id="height_3.7"),
        pytest.param(3.8, id="height_3.8"),
        pytest.param(3.9, id="height_3.9"),
        pytest.param(4.0, id="height_4.0"),
    ],
)
def test_natural_tetration_for_floating_point_overflow(
    height: float,
) -> None:

    actual_result = compute_natural_tetration_via_kneser_method(height)

    assert actual_result == float("inf")