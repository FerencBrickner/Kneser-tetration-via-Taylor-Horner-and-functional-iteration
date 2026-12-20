from math import isnan

import pytest

from natural_tetration import compute_natural_tetration_via_kneser_method


@pytest.mark.parametrize(
    "height",
    [
        pytest.param(3.64 + 0.001j, id="height_3.64+0.001j"),
        pytest.param(3.64 - 0.001j, id="height_3.64-0.001j"),
        pytest.param(3.65 + 0.001j, id="height_3.65+0.001j"),
        pytest.param(3.65 - 0.001j, id="height_3.65-0.001j"),
        pytest.param(3.7 + 0.01j, id="height_3.7+0.01j"),
        pytest.param(3.7 - 0.01j, id="height_3.7-0.01j"),
        pytest.param(3.8 + 0.01j, id="height_3.8+0.01j"),
        pytest.param(3.8 - 0.01j, id="height_3.8-0.01j"),
        pytest.param(3.9 + 0.01j, id="height_3.9+0.01j"),
        pytest.param(3.9 - 0.01j, id="height_3.9-0.01j"),
        pytest.param(4.0 + 0.01j, id="height_4.0+0.01j"),
        pytest.param(4.0 - 0.01j, id="height_4.0-0.01j"),
    ],
)
def test_natural_tetration_for_complex_overflow(
    height: complex,
) -> None:

    actual_result = compute_natural_tetration_via_kneser_method(height)

    assert isinstance(actual_result, complex)
    assert isnan(actual_result.real)
    assert isnan(actual_result.imag)