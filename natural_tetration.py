from cmath import atanh, exp, log
from typing import Final

type Number = complex | float | int


def compute_natural_tetration_via_kneser_method(
    abscissa: Number,
) -> Number:
    """
    Kneser tetration via Taylor expansion, Horner's method, singularity subtraction,
    logarithmic and exponential iteration.

    Ideas:
    https://math.stackexchange.com/a/2308955
    https://mizugadro.mydns.jp/PAPERS/2010vladie.pdf
    """

    _ = "precomputed Taylor coefficients of degrees 1 through 50"

    KNESER_TAYLOR_COEFFICIENTS: Final[tuple[float, ...]] = (
        1.091767351258321,
        0.2714832129016946,
        0.21245324817625628,
        0.06954037613998737,
        0.0442919520904733,
        0.01473674209638939,
        0.00866878181722526,
        0.00279647939838546,
        0.001610631290584272,
        0.0004899272314843773,
        0.0002881810711540458,
        8.009461253854333e-5,
        5.0291141793805404e-5,
        1.2183790344900092e-5,
        8.665533667381575e-6,
        1.687782319317539e-6,
        1.4932532485734926e-6,
        1.9876076420492746e-7,
        2.6086735600432637e-7,
        1.4709954142541902e-8,
        4.683449732741351e-8,
        -1.5492416655467695e-9,
        8.741510781350936e-9,
        -1.1257873101030623e-9,
        1.7079592672707284e-9,
        -3.778583154922985e-10,
        3.4957787651102163e-10,
        -1.0537701234450015e-10,
        7.459097147607505e-11,
        -2.717598206577735e-11,
        1.646076610661447e-11,
        -6.741873152405053e-12,
        3.7253287233194685e-12,
        -1.6390873267935902e-12,
        8.583638311358568e-13,
        -3.9437387391053843e-13,
        2.002523128021887e-13,
        -9.441962242924065e-14,
        4.7120547458493713e-14,
        -2.256291882035597e-14,
        1.115468850616537e-14,
        -5.3907455570163505e-15,
        2.652158491516682e-15,
        -1.2889107655445537e-15,
        6.3266785019566605e-16,
        -3.085457150492336e-16,
        1.5131767717827405e-16,
        -7.396534137094751e-17,
        3.6269876710541876e-17,
        -1.7757255986762984e-17,
    )

    SINGULARITY_SUBTRACTED_TAYLOR_COEFFICIENTS: Final[tuple[float, ...]] = tuple(
        coefficient - (-1) ** (degree + 1) / (degree * 2 ** degree)
            for degree, coefficient in enumerate(
            KNESER_TAYLOR_COEFFICIENTS,
            start=1,
        )
    )

    _ = "validating the abscissa"

    MAXIMUM_IMAGINARY_COMPONENT: Final[float] = 1.2

    assert (
        abs(abscissa) < float("inf") and abs(abscissa.imag) <= MAXIMUM_IMAGINARY_COMPONENT
    ), f"The supported imaginary range is [-{MAXIMUM_IMAGINARY_COMPONENT}, {MAXIMUM_IMAGINARY_COMPONENT}]."

    if abscissa.imag == 0 and abscissa.real <= -2:
        return float("-INF")

    _ = "reducing the abscissa to the centered fundamental strip"

    integer_shift = round(abscissa.real)
    centered_abscissa = abscissa - integer_shift

    _ = "evaluating the singularity-subtracted Taylor series via Horner's method"

    horner_accumulator: Number = 0j

    for coefficient in reversed(SINGULARITY_SUBTRACTED_TAYLOR_COEFFICIENTS):
        horner_accumulator = (
            coefficient + centered_abscissa * horner_accumulator
        )

    _ = "restoring the logarithmic singularity"

    logarithmic_contribution: Number = 2 * atanh(
        centered_abscissa / (4 + centered_abscissa)
    )

    centered_tetration_offset_from_unity: Number = (
        centered_abscissa * horner_accumulator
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
            centered_tetration_offset_from_unity / (2 + centered_tetration_offset_from_unity)
        )

        for _ in range(-integer_shift - 1):
            result = log(result)

    return result.real if abscissa.imag == 0 else result