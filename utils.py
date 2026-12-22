type Number = complex | float | int


def evaluate_polynomial_via_horner(
    abscissa: Number,
    coefficients: tuple[Number, ...],
) -> Number:
    horner_accumulator: Number = 0j

    for coefficient in reversed(coefficients):
        horner_accumulator = (
            coefficient + abscissa * horner_accumulator
        )

    return horner_accumulator
