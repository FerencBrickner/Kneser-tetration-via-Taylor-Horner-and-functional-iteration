import sys
import pytest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from natural_tetration import compute_natural_tetration_via_kneser_method


@pytest.mark.parametrize(
    ("abscissa", "ordinate"),
    [
        pytest.param(-3, float("-inf"), id="below_domain"),
        pytest.param(-2, float("-inf"), id="lower_domain_boundary"),
        pytest.param(-1.99, -4.520317074502467, id="near_lower_domain_boundary"),
        pytest.param(-1.75, -1.357166798728935, id="negative_one_and_three_quarters"),
        pytest.param(-1.5, -0.6960247408860841, id="negative_one_and_half"),
        pytest.param(-1.25, -0.2998386317192154, id="negative_one_and_quarter"),
        pytest.param(-1, 0, id="negative_one"),
        pytest.param(-0.75, 0.25738897967838736, id="negative_three_quarters"),
        pytest.param(-0.5, 0.49856328794111443, id="negative_half"),
        pytest.param(-0.25, 0.7409377748902323, id="negative_quarter"),
        pytest.param(0, 1, id="zero_integer"),
        pytest.param(0.0, 1.0, id="zero_float"),
        pytest.param(0.1, 1.1121114330934079, id="one_tenth"),
        pytest.param(0.25, 1.2935481928718051, id="quarter"),
        pytest.param(1 / 3, 1.4030213821971098, id="one_third"),
        pytest.param(0.5, 1.6463542337511945, id="half"),
        pytest.param(0.75, 2.097901952085191, id="three_quarters"),
        pytest.param(0.9, 2.4432574483385254, id="nine_tenths"),
        pytest.param(1, 2.718281828459045, id="one_integer"),
        pytest.param(1.0, 2.718281828459045, id="one_float"),
        pytest.param(1.25, 3.6456992779819624, id="one_and_quarter"),
        pytest.param(1.5, 5.18803095842919, id="one_and_half"),
        pytest.param(1.75, 8.149054857191826, id="one_and_three_quarters"),
        pytest.param(2, 15.154262241479264, id="two"),
        pytest.param(2.25, 38.309552513824386, id="two_and_quarter"),
        pytest.param(2.5, 179.1155195731989, id="two_and_half"),
        pytest.param(2.75, 3460.1072240859758, id="two_and_three_quarters"),
        pytest.param(3, 3814279.1047602207, id="three"),
    ],
)
def test_natural_tetration_via_kneser_method_with_real_abscissa(
    abscissa: float | int,
    ordinate: float | int,
) -> None:
    assert compute_natural_tetration_via_kneser_method(
        abscissa
    ) == pytest.approx(ordinate, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize(
    ("abscissa", "ordinate"),
    [
        (1.75, 8.149054857191826),
        (1.9, 11.510474516491533),
        (1.95, 13.13857863572158),
        (1.99, 14.714572917758321),
        (1.999, 15.109390729567586),
        (1.9999, 15.14976588804913),
        (2.0, 15.154262241479264),
        (2.0001, 15.158760644286641),
        (2.001, 15.199338691827311),
        (2.01, 15.614452543380782),
        (2.05, 17.68682250922393),
        (2.1, 20.921388476040214),
        (2.25, 38.309552513824386),
    ],
)
def test_natural_tetration_around_two(
    abscissa: float,
    ordinate: float,
) -> None:
    assert compute_natural_tetration_via_kneser_method(
        abscissa
    ) == pytest.approx(ordinate, rel=1e-12, abs=1e-14)