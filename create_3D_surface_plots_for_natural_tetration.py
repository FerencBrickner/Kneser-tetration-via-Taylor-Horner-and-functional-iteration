import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import plotly.graph_objects as go

from natural_tetration import compute_natural_tetration_via_kneser_method


REAL_MINIMUM: Final[float] = -1.99
REAL_MAXIMUM: Final[float] = 3.5

IMAGINARY_MINIMUM: Final[float] = -5.0
IMAGINARY_MAXIMUM: Final[float] = 5.0

REAL_SAMPLE_COUNT: Final[int] = 601
IMAGINARY_SAMPLE_COUNT: Final[int] = 1001

LOGARITHMIC_FLOOR: Final[float] = 1e-16

OUTPUT_DIRECTORY: Final[Path] = Path(__file__).resolve().parent / "surface_plots"

OUTPUT_HTML_FILE: Final[Path] = OUTPUT_DIRECTORY / "tetration_3d_magnitude.html"
OUTPUT_IMAGE_FILE: Final[Path] = OUTPUT_HTML_FILE.with_suffix(".png")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


@contextmanager
def log_step(step_description: str) -> Iterator[None]:
    starting_time = perf_counter()

    logging.info("Starting: %s.", step_description)

    try:
        yield

    except BaseException:
        logging.info(
            "Terminated prematurely: %s. Elapsed time: %.3f seconds.",
            step_description,
            perf_counter() - starting_time,
        )
        raise

    else:
        logging.info(
            "Completed: %s. Elapsed time: %.3f seconds.",
            step_description,
            perf_counter() - starting_time,
        )


def main() -> None:
    configure_logging()

    with log_step("Creating coordinate grid"):

        real_coordinates = np.linspace(
            REAL_MINIMUM,
            REAL_MAXIMUM,
            REAL_SAMPLE_COUNT,
        )

        imaginary_coordinates = np.linspace(
            IMAGINARY_MINIMUM,
            IMAGINARY_MAXIMUM,
            IMAGINARY_SAMPLE_COUNT,
        )

        tetration_values = np.empty(
            (IMAGINARY_SAMPLE_COUNT, REAL_SAMPLE_COUNT),
            dtype=np.complex128,
        )

    with log_step("Computing natural tetration values"):

        for row_index, imaginary_coordinate in enumerate(imaginary_coordinates):
            for column_index, real_coordinate in enumerate(real_coordinates):

                height = complex(real_coordinate, imaginary_coordinate)

                tetration_values[row_index, column_index] = (
                    compute_natural_tetration_via_kneser_method(height)
                )

        logging.info(
            "Computed %d finite tetration values out of %d.",
            np.count_nonzero(np.isfinite(tetration_values)),
            tetration_values.size,
        )

    with log_step("Computing phase values"):

        phase_values = np.angle(tetration_values)

    with log_step("Computing logarithmic magnitudes"):

        with np.errstate(over="ignore", invalid="ignore"):
            logarithmic_magnitudes = np.log10(
                np.maximum(
                    np.abs(tetration_values),
                    LOGARITHMIC_FLOOR,
                )
            )

        logarithmic_magnitudes[
            ~np.isfinite(logarithmic_magnitudes)
        ] = np.nan

    with log_step("Compressing logarithmic magnitudes via arcsinh"):

        compressed_magnitudes = np.arcsinh(logarithmic_magnitudes)

    with log_step("Creating 3D phase-colored magnitude surface"):

        figure = go.Figure(
            data=go.Surface(
                x=real_coordinates,
                y=imaginary_coordinates,
                z=compressed_magnitudes,
                surfacecolor=phase_values,
                colorscale=[
                    [0.0, "cyan"],
                    [1 / 6, "blue"],
                    [2 / 6, "magenta"],
                    [3 / 6, "red"],
                    [4 / 6, "yellow"],
                    [5 / 6, "lime"],
                    [1.0, "cyan"],
                ],
                cmin=-np.pi,
                cmax=np.pi,
                connectgaps=False,
                colorbar=dict(
                    title="Phase",
                    tickvals=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                    ticktext=["−π", "−π/2", "0", "π/2", "π"],
                ),
                lighting=dict(
                    ambient=0.7,
                    diffuse=0.8,
                    specular=0.3,
                    roughness=0.6,
                ),
            )
        )

        figure.update_layout(
            margin=dict(l=0, r=20, t=60, b=20),
            template="plotly_white",
            title=dict(
                text="Kneser's Natural Tetration - Phase-Colored Magnitude Surface",
                x=0.5,
                font=dict(size=22),
            ),
            scene=dict(
                xaxis_title="Real component of height",
                yaxis_title="Imaginary component of height",
                zaxis_title="arsinh(log₁₀|tet(z)|)",
                aspectmode="manual",
                aspectratio=dict(
                    x=1.0,
                    y=1.8,
                    z=0.85,
                ),
                camera=dict(
                    eye=dict(x=-0.88, y=1.36, z=1.2),
                    up=dict(x=0, y=0, z=1),
                    projection=dict(type="orthographic"),
                ),
            ),
        )

    with log_step("Saving interactive 3D magnitude surface"):

        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

        figure.write_html(
            str(OUTPUT_HTML_FILE),
            include_plotlyjs=True,
            auto_open=False,
        )

        logging.info("Output file: %s", OUTPUT_HTML_FILE)

    with log_step("Saving static 3D magnitude surface"):

        figure.write_image(
            str(OUTPUT_IMAGE_FILE),
            width=1200,
            height=900,
            scale=2,
        )

        logging.info("Output image: %s", OUTPUT_IMAGE_FILE)


if __name__ == "__main__":
    main()
