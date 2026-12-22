from math import ceil, pi
from cmath import exp
from utils import evaluate_polynomial_via_horner
from typing import Final

type Number = complex | float | int
from precomputed_coefficients import (
    ASYMPTOTIC_FIXED_POINT,
    ASYMPTOTIC_EXPANSION_PARAMETER,
    ASYMPTOTIC_PERIODIC_COEFFICIENT,
    ASYMPTOTIC_COEFFICIENTS,
)

ASYMPTOTIC_DIRECT_EVALUATION_INTERCEPT: Final[float] = 4.0

ASYMPTOTIC_DIRECT_EVALUATION_SLOPE: Final[float] = (
    ASYMPTOTIC_FIXED_POINT.real / ASYMPTOTIC_FIXED_POINT.imag
)


def helper_evaluate_asymptotic_tetration(
    abscissa: Number,
) -> complex:
    """
    Evaluating natural tetration using an asymptotic expansion
    around the complex fixed point of the exponential function.
    """

    _ = "reflecting the abscissa into the upper half-plane"

    reflected_abscissa = complex(
        abscissa.real,
        abs(abscissa.imag),
    )

    _ = "determining the required exponential iteration count"

    minimum_imaginary_component = (
        ASYMPTOTIC_DIRECT_EVALUATION_INTERCEPT
        + ASYMPTOTIC_DIRECT_EVALUATION_SLOPE
        * reflected_abscissa.real
    )

    integer_shift: int = 0

    if reflected_abscissa.imag < minimum_imaginary_component:
        integer_shift = ceil(
            (
                minimum_imaginary_component
                - reflected_abscissa.imag
            ) / ASYMPTOTIC_DIRECT_EVALUATION_SLOPE
        )

    shifted_abscissa = reflected_abscissa - integer_shift

    _ = "computing the asymptotic expansion variable"

    epsilon = exp(
        ASYMPTOTIC_FIXED_POINT * shifted_abscissa
        + ASYMPTOTIC_EXPANSION_PARAMETER
    )

    _ = "evaluating the asymptotic polynomial via Horner's method"

    polynomial_contribution = complex(
        evaluate_polynomial_via_horner(
            epsilon,
            ASYMPTOTIC_COEFFICIENTS,
        )
    )

    _ = "computing the periodic correction"

    periodic_contribution = (
        ASYMPTOTIC_PERIODIC_COEFFICIENT
        * epsilon
        * exp(2j * pi * shifted_abscissa)
    )

    result = polynomial_contribution + periodic_contribution

    _ = "applying exponential iteration when necessary"

    for _ in range(integer_shift):
        try:
            result = exp(result)

        except OverflowError:
            return complex(float("nan"), float("nan"))

    _ = "restoring complex conjugation symmetry"

    return result.conjugate() if abscissa.imag < 0 else result
