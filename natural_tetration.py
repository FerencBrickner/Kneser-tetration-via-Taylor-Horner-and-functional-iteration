from cmath import atanh, exp, log
from typing import Final, Literal

from precomputed_coefficients import (
    SINGULARITY_SUBTRACTED_TAYLOR_COEFFICIENTS,
    PADE_NUMERATOR_COEFFICIENTS,
    PADE_DENOMINATOR_COEFFICIENTS,
)

type Number = complex | float | int
type ApproximationMethod = Literal["Taylor", "Pade"]


TAYLOR_MAXIMUM_IMAGINARY_COMPONENT: Final[float] = 1.9
PADE_MAXIMUM_IMAGINARY_COMPONENT: Final[float] = 2.2


def evaluate_polynomial_via_horner(
    abscissa: Number,
    coefficients: tuple[float, ...],
) -> Number:
    horner_accumulator: Number = 0j

    for coefficient in reversed(coefficients):
        horner_accumulator = (
            coefficient + abscissa * horner_accumulator
        )

    return horner_accumulator


class UnknownApproximationMethod(ValueError):
    """Unknown approximation method."""


def compute_natural_tetration_via_kneser_method(
    abscissa: Number,
    *,
    approximation: ApproximationMethod = "Pade",
) -> Number:
    """
    Kneser tetration via Taylor or Pade approximation, Horner's method,
    singularity subtraction, logarithmic and exponential iteration.

    Ideas:
    https://math.stackexchange.com/a/2308955
    https://mizugadro.mydns.jp/PAPERS/2010vladie.pdf
    https://tetrationforum.org/printthread.php?tid=221

    The Taylor approximation supports imaginary heights in [-1.9, 1.9].
    The Pade approximation supports imaginary heights in [-2.2, 2.2].
    """

    _ = "validating the selected approximation method and abscissa"

    if approximation == "Taylor":
        maximum_imaginary_component = TAYLOR_MAXIMUM_IMAGINARY_COMPONENT

    elif approximation == "Pade":
        maximum_imaginary_component = PADE_MAXIMUM_IMAGINARY_COMPONENT

    else:
        raise UnknownApproximationMethod(f"{approximation!r}.")

    assert (
        abs(abscissa) < float("inf")
        and abs(abscissa.imag) <= maximum_imaginary_component
    ), (
        f"The supported imaginary range for {approximation} is "
        f"[-{maximum_imaginary_component}, {maximum_imaginary_component}]."
    )

    if abscissa.imag == 0 and abscissa.real <= -2:
        return float("-INF")

    _ = "reducing the abscissa to the centered fundamental strip"

    integer_shift = round(abscissa.real)
    centered_abscissa = abscissa - integer_shift
    scaled_centered_abscissa = centered_abscissa / 2

    _ = "evaluating the singularity-subtracted approximation via Horner's method"

    if approximation == "Taylor":
        regular_contribution: Number = (
            evaluate_polynomial_via_horner(
                scaled_centered_abscissa,
                SINGULARITY_SUBTRACTED_TAYLOR_COEFFICIENTS,
            )
        )

    else:
        pade_numerator = evaluate_polynomial_via_horner(
            scaled_centered_abscissa,
            PADE_NUMERATOR_COEFFICIENTS,
        )

        pade_denominator = evaluate_polynomial_via_horner(
            scaled_centered_abscissa,
            PADE_DENOMINATOR_COEFFICIENTS,
        )

        regular_contribution = pade_numerator / pade_denominator

    _ = "restoring the logarithmic singularity"

    logarithmic_contribution: Number = 2 * atanh(
        centered_abscissa / (4 + centered_abscissa)
    )

    centered_tetration_offset_from_unity: Number = (
        scaled_centered_abscissa * regular_contribution
        + logarithmic_contribution
    )

    _ = "applying exponential or logarithmic iteration"

    if integer_shift >= 0:
        _ = "applying exponential iteration"
        result = 1 + centered_tetration_offset_from_unity

        for _ in range(integer_shift):
            try:
                result = exp(result)

            except OverflowError:
                if abscissa.imag == 0.0:
                    return float("inf")

                return complex(float("nan"), float("nan"))

    else:
        _ = "applying logarithmic iteration"
        result = 2 * atanh(
            centered_tetration_offset_from_unity
            / (2 + centered_tetration_offset_from_unity)
        )

        for _ in range(-integer_shift - 1):
            result = log(result)

    return result.real if abscissa.imag == 0 else result
