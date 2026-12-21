from cmath import atanh, exp, log
from typing import Final, Literal

from precomputed_coefficients import (
    SINGULARITY_SUBTRACTED_TAYLOR_COEFFICIENTS,
    PADE_NUMERATOR_COEFFICIENTS,
    PADE_DENOMINATOR_COEFFICIENTS,
    SHIFTED_TAYLOR_COEFFICIENTS,
)

from utils import evaluate_polynomial_via_horner

type Number = complex | float | int
type ApproximationMethod = Literal["Taylor", "Pade"]


TAYLOR_MAXIMUM_IMAGINARY_COMPONENT: Final[float] = 1.9
PADE_MAXIMUM_IMAGINARY_COMPONENT: Final[float] = 2.2


SHIFTED_TAYLOR_MAXIMUM_IMAGINARY_COMPONENT: Final[float] = 4.5
SHIFTED_TAYLOR_EXPANSION_CENTER: Final[complex] = 3j

class UnknownApproximationMethod(ValueError):
    """Unknown approximation method."""


def compute_natural_tetration_via_kneser_method(
    abscissa: Number,
    *,
    approximation: ApproximationMethod = "Taylor",
) -> Number:
    """
    Kneser tetration via Taylor or Pade approximation, Horner's method,
    singularity subtraction, logarithmic and exponential iteration.

    Ideas:
    https://math.stackexchange.com/a/2308955
    https://mizugadro.mydns.jp/PAPERS/2010vladie.pdf
    https://tetrationforum.org/printthread.php?tid=221

    Both approximation methods support imaginary heights in [-4.5, 4.5].

    The central Taylor approximation is used when abs(Im(z)) <= 1.9.
    The central Pade approximation is used when abs(Im(z)) <= 2.2.

    Outside these central regions, shifted Taylor expansions
    centered at +3j and -3j are employed.
    """

    _ = "validating the selected approximation method and abscissa"

    if approximation == "Taylor":
        central_maximum_imaginary_component = (
            TAYLOR_MAXIMUM_IMAGINARY_COMPONENT
        )

    elif approximation == "Pade":
        central_maximum_imaginary_component = (
            PADE_MAXIMUM_IMAGINARY_COMPONENT
        )

    else:
        raise UnknownApproximationMethod(f"{approximation!r}.")

    assert (
            abs(abscissa) < float("inf")
            and abs(abscissa.imag) <= SHIFTED_TAYLOR_MAXIMUM_IMAGINARY_COMPONENT
    ), (
        "The supported imaginary range is "
        f"[-{SHIFTED_TAYLOR_MAXIMUM_IMAGINARY_COMPONENT}, "
        f"{SHIFTED_TAYLOR_MAXIMUM_IMAGINARY_COMPONENT}]."
    )

    if abscissa.imag == 0 and abscissa.real <= -2:
        return float("-INF")

    _ = "reducing the abscissa to the centered fundamental strip"

    integer_shift = round(abscissa.real)
    centered_abscissa = abscissa - integer_shift
    scaled_centered_abscissa = centered_abscissa / 2

    _ = "selecting and evaluating the appropriate approximation"

    if abs(centered_abscissa.imag) > central_maximum_imaginary_component:

        _ = "reflecting the centered abscissa into the upper half-plane"

        reflected_abscissa = (
            centered_abscissa.conjugate()
            if centered_abscissa.imag < 0
            else centered_abscissa
        )

        _ = "scaling the abscissa relative to the shifted expansion center"

        shifted_scaled_abscissa = (
            (
                    reflected_abscissa - SHIFTED_TAYLOR_EXPANSION_CENTER
            ) / 2
        )

        _ = "evaluating the shifted Taylor series via Horner's method"

        centered_tetration_value = evaluate_polynomial_via_horner(
            shifted_scaled_abscissa,
            SHIFTED_TAYLOR_COEFFICIENTS,
        )

        _ = "restoring complex conjugation symmetry"

        if centered_abscissa.imag < 0:
            centered_tetration_value = centered_tetration_value.conjugate()

        centered_tetration_offset_from_unity = (
            centered_tetration_value - 1
        )

    else:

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
