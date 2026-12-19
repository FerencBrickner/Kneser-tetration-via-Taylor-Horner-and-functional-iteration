import sys
import pytest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from natural_tetration import compute_natural_tetration_via_kneser_method


@pytest.mark.parametrize(
    ("abscissa", "ordinate"),
    [
        pytest.param(0.1j, 0.9972921071997708 + 0.10896472393190633j, id="positive_imaginary"),
        pytest.param(-0.1j, 0.9972921071997708 - 0.10896472393190633j, id="negative_imaginary"),
        pytest.param(0.5j, 0.9362556728268763 + 0.5206464291883551j, id="upper_boundary"),
        pytest.param(-0.5j, 0.9362556728268763 - 0.5206464291883551j, id="lower_boundary"),
        pytest.param(0.25 + 0.3j, 1.2528518216405715 + 0.37346780295749477j, id="first_quadrant"),
        pytest.param(-0.25 + 0.5j, 0.7093857675443064 + 0.4762207570628625j, id="second_quadrant"),
        pytest.param(-0.25 - 0.5j, 0.7093857675443064 - 0.4762207570628625j, id="third_quadrant"),
        pytest.param(0.25 - 0.3j, 1.2528518216405715 - 0.37346780295749477j, id="fourth_quadrant"),
        pytest.param(0.5 + 0.5j, 1.4706095824547087 + 0.7268878353704448j, id="upper_strip_corner"),
        pytest.param(0.5 - 0.5j, 1.4706095824547087 - 0.7268878353704448j, id="lower_strip_corner"),
        pytest.param(1 + 0.25j, 2.576653260301541 + 0.7121805081161019j, id="positive_shift_upper"),
        pytest.param(1 - 0.25j, 2.576653260301541 - 0.7121805081161019j, id="positive_shift_lower"),
        pytest.param(1.5 + 0.1j, 5.085015111249358 + 0.8049291612896716j, id="fractional_shift_upper"),
        pytest.param(1.5 - 0.1j, 5.085015111249358 - 0.8049291612896716j, id="fractional_shift_lower"),
        pytest.param(2 + 0.1j, 14.164680608860843 + 4.301253661678832j, id="double_positive_shift_upper"),
        pytest.param(2 - 0.1j, 14.164680608860843 - 4.301253661678832j, id="double_positive_shift_lower"),
        pytest.param(-1 + 0.25j, 0.019417460459167365 + 0.26766394272437977j, id="negative_shift_upper"),
        pytest.param(-1 - 0.25j, 0.019417460459167365 - 0.26766394272437977j, id="negative_shift_lower"),
        pytest.param(-2 + 0.25j, -1.3153986012571022 + 1.4983790077769146j, id="above_singularity"),
        pytest.param(-2 - 0.25j, -1.3153986012571022 - 1.4983790077769146j, id="below_singularity"),
        pytest.param(-2.25 + 0.3j, -0.7944010067664378 + 2.1328212812333684j, id="above_branch_cut"),
        pytest.param(-2.25 - 0.3j, -0.7944010067664378 - 2.1328212812333684j, id="below_branch_cut"),
    ],
)
def test_natural_tetration_via_kneser_method_with_complex_abscissa(
    abscissa: complex,
    ordinate: complex,
) -> None:
    assert compute_natural_tetration_via_kneser_method(
        abscissa
    ) == pytest.approx(ordinate, rel=1e-12, abs=1e-14)