import sys
import pytest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from natural_tetration import compute_natural_tetration_via_kneser_method


@pytest.mark.parametrize(
    ("abscissa", "ordinate"),
    [
        pytest.param(0.1j, 0.9972921071997708 + 0.10896472393190633j, id="old_positive_imaginary"),
        pytest.param(-0.1j, 0.9972921071997708 - 0.10896472393190633j, id="old_negative_imaginary"),
        pytest.param(0.5j, 0.9362556728268763 + 0.5206464291883551j, id="old_upper_boundary"),
        pytest.param(-0.5j, 0.9362556728268763 - 0.5206464291883551j, id="old_lower_boundary"),
        pytest.param(0.25 + 0.3j, 1.2528518216405715 + 0.37346780295749477j, id="old_first_quadrant"),
        pytest.param(-0.25 + 0.5j, 0.7093857675443064 + 0.4762207570628625j, id="old_second_quadrant"),
        pytest.param(-0.25 - 0.5j, 0.7093857675443064 - 0.4762207570628625j, id="old_third_quadrant"),
        pytest.param(0.25 - 0.3j, 1.2528518216405715 - 0.37346780295749477j, id="old_fourth_quadrant"),
        pytest.param(0.5 + 0.5j, 1.4706095824547087 + 0.7268878353704448j, id="old_upper_strip_corner"),
        pytest.param(0.5 - 0.5j, 1.4706095824547087 - 0.7268878353704448j, id="old_lower_strip_corner"),
        pytest.param(1 + 0.25j, 2.576653260301541 + 0.7121805081161019j, id="old_positive_shift_upper"),
        pytest.param(1 - 0.25j, 2.576653260301541 - 0.7121805081161019j, id="old_positive_shift_lower"),
        pytest.param(1.5 + 0.1j, 5.085015111249358 + 0.8049291612896716j, id="old_fractional_shift_upper"),
        pytest.param(1.5 - 0.1j, 5.085015111249358 - 0.8049291612896716j, id="old_fractional_shift_lower"),
        pytest.param(2 + 0.1j, 14.164680608860843 + 4.301253661678832j, id="old_double_positive_shift_upper"),
        pytest.param(2 - 0.1j, 14.164680608860843 - 4.301253661678832j, id="old_double_positive_shift_lower"),
        pytest.param(-1 + 0.25j, 0.019417460459167365 + 0.26766394272437977j, id="old_negative_shift_upper"),
        pytest.param(-1 - 0.25j, 0.019417460459167365 - 0.26766394272437977j, id="old_negative_shift_lower"),
        pytest.param(-2 + 0.25j, -1.3153986012571022 + 1.4983790077769146j, id="old_above_singularity"),
        pytest.param(-2 - 0.25j, -1.3153986012571022 - 1.4983790077769146j, id="old_below_singularity"),
        pytest.param(-2.25 + 0.3j, -0.7944010067664378 + 2.1328212812333684j, id="old_above_branch_cut"),
        pytest.param(-2.25 - 0.3j, -0.7944010067664378 - 2.1328212812333684j, id="old_below_branch_cut"),
        pytest.param(0.8j, 0.85129291145694 + 0.77752734034087j, id="new_positive_extended_imaginary"),
        pytest.param(-0.8j, 0.85129291145694 - 0.77752734034087j, id="new_negative_extended_imaginary"),
        pytest.param(1.0j, 0.78569638858019 + 0.91630262108129j, id="new_positive_imaginary_unit"),
        pytest.param(-1.0j, 0.78569638858019 - 0.91630262108129j, id="new_negative_imaginary_unit"),
        pytest.param(1.1j, 0.75214795374738 + 0.97572766747336j, id="new_near_upper_boundary"),
        pytest.param(-1.1j, 0.75214795374738 - 0.97572766747336j, id="new_near_lower_boundary"),
        pytest.param(1.2j, 0.71883447558204 + 1.02875270845089j, id="new_upper_boundary"),
        pytest.param(-1.2j, 0.71883447558204 - 1.02875270845089j, id="new_lower_boundary"),
        pytest.param(0.5 + 1.2j, 0.9493667660145424 + 1.280652413878352j, id="new_upper_right_strip_corner"),
        pytest.param(-0.5 + 1.2j, 0.4663512321296952 + 0.932876868294664j, id="new_upper_left_strip_corner"),
        pytest.param(0.5 - 1.2j, 0.9493667660145424 - 1.280652413878352j, id="new_lower_right_strip_corner"),
        pytest.param(-0.5 - 1.2j, 0.4663512321296952 - 0.932876868294664j, id="new_lower_left_strip_corner"),
        pytest.param(1 + 1.2j, 1.058622348861515 + 1.75789287207613j, id="new_positive_shift_upper"),
        pytest.param(1 - 1.2j, 1.058622348861515 - 1.75789287207613j, id="new_positive_shift_lower"),
        pytest.param(1.5 + 1.2j, 0.7392777177257641 + 2.476065586129139j, id="new_fractional_shift_upper"),
        pytest.param(1.5 - 1.2j, 0.7392777177257641 - 2.476065586129139j, id="new_fractional_shift_lower"),
        pytest.param(2 + 1.2j, -0.5361457836375923 + 2.832094980570158j, id="new_double_positive_shift_upper"),
        pytest.param(2 - 1.2j, -0.5361457836375923 - 2.832094980570158j, id="new_double_positive_shift_lower"),
        pytest.param(-1 + 1.2j, 0.2271451400960087 + 0.960914013391855j, id="new_negative_shift_upper"),
        pytest.param(-1 - 1.2j, 0.2271451400960087 - 0.960914013391855j, id="new_negative_shift_lower"),
        pytest.param(-2 + 1.2j, -0.01268420934937852 + 1.338672767054617j, id="new_above_singularity"),
        pytest.param(-2 - 1.2j, -0.01268420934937852 - 1.338672767054617j, id="new_below_singularity"),
        pytest.param(-2.25 + 1.2j, 0.02680898637326207 + 1.449961585669001j, id="new_above_branch_cut"),
        pytest.param(-2.25 - 1.2j, 0.02680898637326207 - 1.449961585669001j, id="new_below_branch_cut"),
    ],
)
def test_natural_tetration_via_kneser_method_with_complex_abscissa(
    abscissa: complex,
    ordinate: complex,
) -> None:
    assert compute_natural_tetration_via_kneser_method(
        abscissa
    ) == pytest.approx(ordinate, rel=1e-12, abs=1e-14)