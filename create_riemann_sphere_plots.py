"""Visualize Kneser's natural tetration on the Riemann sphere.

Run next to natural_tetration.py (with the asymptotic expansion enabled).
The north pole represents infinity and the south pole represents zero.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import plotly.graph_objects as go
from plotly.colors import get_colorscale

from natural_tetration import compute_natural_tetration_via_kneser_method


LATITUDE_SAMPLE_COUNT: Final[int] = 241
LONGITUDE_SAMPLE_COUNT: Final[int] = 481

COORDINATE_TOLERANCE: Final[float] = 1e-15
LOGARITHMIC_MAGNITUDE_MINIMUM: Final[float] = -2.0
LOGARITHMIC_MAGNITUDE_MAXIMUM: Final[float] = 2.0

PHASE_MINIMUM: Final[float] = -np.pi
PHASE_MAXIMUM: Final[float] = np.pi
INVALID_COLOR: Final[str] = "rgb(145, 145, 145)"

PHASE_COLORSCALE: Final[tuple[tuple[float, str], ...]] = (
    (0.0, "cyan"),
    (1 / 6, "blue"),
    (2 / 6, "magenta"),
    (3 / 6, "red"),
    (4 / 6, "yellow"),
    (5 / 6, "lime"),
    (1.0, "cyan"),
)

MAGNITUDE_COLORSCALE: Final[tuple[tuple[float, str], ...]] = tuple(
    (position, color)
    for position, color in get_colorscale("Viridis")
)

GENERAL_CAMERA_EYE: Final[tuple[float, float, float]] = (0.70, 0.65, 1.15)
NORTHERN_CAMERA_EYE: Final[tuple[float, float, float]] = (0.0, 0.0, 1.50)
SOUTHERN_CAMERA_EYE: Final[tuple[float, float, float]] = (0.0, 0.0, -1.50)

GENERAL_CAMERA_UP: Final[tuple[float, float, float]] = (0.0, 0.0, 1.0)
HEMISPHERE_CAMERA_UP: Final[tuple[float, float, float]] = (0.0, 1.0, 0.0)

SPHERE_ASPECT_RATIO: Final[float] = 1.7

IMAGE_WIDTH: Final[int] = 1200
IMAGE_HEIGHT: Final[int] = 1000
IMAGE_SCALE: Final[int] = 2

LOGGING_ROW_INTERVAL: Final[int] = 15
MAXIMUM_LOGGED_NUMERICAL_ERRORS: Final[int] = 5

OUTPUT_DIRECTORY: Final[Path] = (
    Path(__file__).resolve().parent / "riemann_sphere_plots"
)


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


def create_riemann_sphere_grid() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    colatitudes = np.linspace(0.0, np.pi, LATITUDE_SAMPLE_COUNT)
    longitudes = np.linspace(-np.pi, np.pi, LONGITUDE_SAMPLE_COUNT)

    sine_colatitudes = np.sin(colatitudes)
    sine_longitudes = np.sin(longitudes)
    cosine_longitudes = np.cos(longitudes)

    # Keep both poles and the real/imaginary axes exact.
    sine_colatitudes[[0, -1]] = 0.0
    sine_longitudes[np.abs(sine_longitudes) < COORDINATE_TOLERANCE] = 0.0
    cosine_longitudes[np.abs(cosine_longitudes) < COORDINATE_TOLERANCE] = 0.0

    sphere_x = sine_colatitudes[:, None] * cosine_longitudes[None, :]
    sphere_y = sine_colatitudes[:, None] * sine_longitudes[None, :]
    sphere_z = np.broadcast_to(np.cos(colatitudes)[:, None], sphere_x.shape)

    # Inverse stereographic projection: z = cot(theta / 2) * exp(i * phi).
    # Computing cot(theta / 2) avoids cancellation in 1 - cos(theta).
    radii = np.empty(LATITUDE_SAMPLE_COUNT, dtype=np.float64)
    radii[0] = np.nan  # Infinity is not passed to the tetration function.
    radii[1:] = (
        np.cos(colatitudes[1:] / 2) / np.sin(colatitudes[1:] / 2)
    )
    radii[-1] = 0.0
    radii[np.abs(radii - 1.0) < COORDINATE_TOLERANCE] = 1.0

    abscissae = radii[:, None] * (
        cosine_longitudes[None, :] + 1j * sine_longitudes[None, :]
    )

    logging.info(
        "Created %d sphere vertices; largest sampled finite |z|: %.3f.",
        abscissae.size,
        np.nanmax(np.abs(abscissae)),
    )

    return sphere_x, sphere_y, sphere_z, abscissae


def compute_tetration_values(abscissae: np.ndarray) -> np.ndarray:
    tetration_values = np.full(
        abscissae.shape,
        complex(float("nan"), float("nan")),
        dtype=np.complex128,
    )

    # The real interval (-infinity, -2] lies on the branch cut.
    branch_cut = (abscissae.imag == 0.0) & (abscissae.real <= -2.0)
    evaluable_abscissae = np.isfinite(abscissae) & ~branch_cut

    numerical_error_count = 0

    for row_index, abscissa_row in enumerate(abscissae):
        for column_index, abscissa in enumerate(abscissa_row):
            if not evaluable_abscissae[row_index, column_index]:
                continue

            try:
                tetration_values[row_index, column_index] = (
                    compute_natural_tetration_via_kneser_method(complex(abscissa))
                )

            except (OverflowError, ZeroDivisionError, ValueError) as error:
                # A numerical failure should not prevent the entire plot.
                # AssertionError and programming errors still propagate.
                numerical_error_count += 1

                if numerical_error_count <= MAXIMUM_LOGGED_NUMERICAL_ERRORS:
                    logging.warning(
                        "Could not evaluate tetration at %s: %s.",
                        abscissa,
                        error,
                    )

        completed_row_count = row_index + 1

        if (
            completed_row_count % LOGGING_ROW_INTERVAL == 0
            or completed_row_count == abscissae.shape[0]
        ):
            logging.info(
                "Evaluated %d/%d sphere rows (%.1f%%).",
                completed_row_count,
                abscissae.shape[0],
                100 * completed_row_count / abscissae.shape[0],
            )

    logging.info(
        "Finite results: %d; branch-cut vertices: %d; infinity vertices: %d; "
        "caught numerical errors: %d; non-finite results at attempted vertices: %d.",
        np.count_nonzero(np.isfinite(tetration_values)),
        np.count_nonzero(branch_cut),
        np.count_nonzero(~np.isfinite(abscissae)),
        numerical_error_count,
        np.count_nonzero(evaluable_abscissae & ~np.isfinite(tetration_values)),
    )

    return tetration_values


def create_colorscale_with_invalid_color(
    colorscale: tuple[tuple[float, str], ...],
    minimum: float,
    maximum: float,
) -> list[list[float | str]]:
    # Reserve one extra numerical unit below the valid color interval.
    # Gray is not part of the mathematical color scale.
    invalid_value = minimum - 1.0
    valid_interval_start = (minimum - invalid_value) / (maximum - invalid_value)

    return [
        [0.0, INVALID_COLOR],
        [valid_interval_start * 0.99, INVALID_COLOR],
        *[
            [
                valid_interval_start + position * (1.0 - valid_interval_start),
                color,
            ]
            for position, color in colorscale
        ],
    ]


def create_camera(
    eye: tuple[float, float, float],
    up: tuple[float, float, float],
) -> dict:
    return dict(
        eye=dict(zip(("x", "y", "z"), eye)),
        up=dict(zip(("x", "y", "z"), up)),
        projection=dict(type="orthographic"),
    )


def create_sphere_figure(
    sphere_x: np.ndarray,
    sphere_y: np.ndarray,
    sphere_z: np.ndarray,
    abscissae: np.ndarray,
    tetration_values: np.ndarray,
    color_values: np.ndarray,
    colorscale: tuple[tuple[float, str], ...],
    minimum: float,
    maximum: float,
    colorbar_title: str,
    tick_values: list[float],
    tick_text: list[str],
    plot_title: str,
) -> go.Figure:
    invalid_value = minimum - 1.0

    displayed_color_values = np.where(
        np.isnan(color_values),
        invalid_value,
        np.clip(color_values, minimum, maximum),
    )

    hover_data = np.stack(
        (
            abscissae.real,
            abscissae.imag,
            tetration_values.real,
            tetration_values.imag,
            color_values,
        ),
        axis=-1,
    )

    figure = go.Figure(
        data=go.Surface(
            x=sphere_x,
            y=sphere_y,
            z=sphere_z,
            surfacecolor=displayed_color_values,
            customdata=hover_data,
            hovertemplate=(
                "Re(z): %{customdata[0]:.6g}<br>"
                "Im(z): %{customdata[1]:.6g}<br>"
                "Re(T(z)): %{customdata[2]:.6g}<br>"
                "Im(T(z)): %{customdata[3]:.6g}<br>"
                + colorbar_title + ": %{customdata[4]:.6g}"
                "<extra></extra>"
            ),
            colorscale=create_colorscale_with_invalid_color(
                colorscale,
                minimum,
                maximum,
            ),
            cmin=invalid_value,
            cmax=maximum,
            colorbar=dict(
                title=colorbar_title,
                len=0.85,
                tickvals=[invalid_value, *tick_values],
                ticktext=["Undefined", *tick_text],
            ),
            lighting=dict(
                ambient=1.0,
                diffuse=0.0,
                specular=0.0,
                roughness=1.0,
                fresnel=0.0,
            ),
        )
    )

    invisible_axis = dict(visible=False, range=[-1.05, 1.05])

    figure.update_layout(
        template="plotly_white",
        title=dict(text=plot_title, x=0.5, font=dict(size=22)),
        margin=dict(l=20, r=20, t=80, b=35),
        annotations=[
            dict(
                text="Gray: undefined or unavailable values",
                x=0.5,
                y=0,
                yref="paper",
                xref="paper",
                yanchor="top",
                showarrow=False,
                font=dict(size=12),
            )
        ],
        scene=dict(
            xaxis=invisible_axis,
            yaxis=invisible_axis,
            zaxis=invisible_axis,
            aspectmode="manual",
            aspectratio=dict(
                x=SPHERE_ASPECT_RATIO,
                y=SPHERE_ASPECT_RATIO,
                z=SPHERE_ASPECT_RATIO,
            ),
            camera=create_camera(GENERAL_CAMERA_EYE, GENERAL_CAMERA_UP),
        ),
    )

    return figure


def save_sphere_plots(
    figure: go.Figure,
    file_stem: str,
    plot_title: str,
) -> None:
    html_file = OUTPUT_DIRECTORY / f"{file_stem}.html"

    with log_step(f"Saving interactive sphere: {html_file.name}"):
        figure.write_html(
            str(html_file),
            include_plotlyjs=True,
            auto_open=False,
        )

        logging.info(
            "Output file: %s (%.2f MB).",
            html_file,
            html_file.stat().st_size / 1_000_000,
        )

    for view_name, camera_eye, camera_up, subtitle in (
        ("", GENERAL_CAMERA_EYE, GENERAL_CAMERA_UP, ""),
        (
            "_north",
            NORTHERN_CAMERA_EYE,
            HEMISPHERE_CAMERA_UP,
            "<br><sup>Northern hemisphere (|z| ≥ 1)</sup>",
        ),
        (
            "_south",
            SOUTHERN_CAMERA_EYE,
            HEMISPHERE_CAMERA_UP,
            "<br><sup>Southern hemisphere (|z| ≤ 1)</sup>",
        ),
    ):
        image_file = OUTPUT_DIRECTORY / f"{file_stem}{view_name}.png"

        with log_step(f"Saving static sphere: {image_file.name}"):
            figure.update_layout(
                title=dict(text=plot_title + subtitle, font=dict(size=20)),
                scene_camera=create_camera(camera_eye, camera_up),
            )

            figure.write_image(
                str(image_file),
                width=IMAGE_WIDTH,
                height=IMAGE_HEIGHT,
                scale=IMAGE_SCALE,
            )

            logging.info("Output image: %s.", image_file)


def main() -> None:
    with log_step("Creating output directory"):
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    with log_step("Creating uniform angular grid on the Riemann sphere"):
        sphere_x, sphere_y, sphere_z, abscissae = create_riemann_sphere_grid()

    with log_step("Computing natural tetration values"):
        tetration_values = compute_tetration_values(abscissae)

    with log_step("Computing phase and logarithmic magnitude values"):
        finite_results = np.isfinite(tetration_values)

        phase_values = np.where(
            finite_results & (tetration_values != 0.0),
            np.angle(tetration_values),
            np.nan,
        )

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logarithmic_magnitudes = np.where(
                finite_results,
                np.log10(np.abs(tetration_values)),
                np.nan,
            )

        # Positive infinity on the real axis is the implementation's
        # explicit real-overflow sentinel. Complex NaNs remain unknown.
        real_overflow = (
            (abscissae.imag == 0.0)
            & np.isposinf(tetration_values.real)
            & (tetration_values.imag == 0.0)
        )
        logarithmic_magnitudes[real_overflow] = np.inf

        logging.info(
            "Undefined phase vertices: %d; unavailable magnitude vertices: %d.",
            np.count_nonzero(np.isnan(phase_values)),
            np.count_nonzero(np.isnan(logarithmic_magnitudes)),
        )
        logging.info(
            "Magnitude vertices saturated at the lower/upper color bounds: %d/%d.",
            np.count_nonzero(
                logarithmic_magnitudes <= LOGARITHMIC_MAGNITUDE_MINIMUM
            ),
            np.count_nonzero(
                logarithmic_magnitudes >= LOGARITHMIC_MAGNITUDE_MAXIMUM
            ),
        )

    for (
        plot_name,
        color_values,
        colorscale,
        minimum,
        maximum,
        colorbar_title,
        tick_values,
        tick_text,
    ) in (
        (
            "Phase",
            phase_values,
            PHASE_COLORSCALE,
            PHASE_MINIMUM,
            PHASE_MAXIMUM,
            "arg(T(z))",
            [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi],
            ["−π", "−π/2", "0", "π/2", "π"],
        ),
        (
            "Magnitude",
            logarithmic_magnitudes,
            MAGNITUDE_COLORSCALE,
            LOGARITHMIC_MAGNITUDE_MINIMUM,
            LOGARITHMIC_MAGNITUDE_MAXIMUM,
            "log₁₀|T(z)|",
            [
                LOGARITHMIC_MAGNITUDE_MINIMUM,
                LOGARITHMIC_MAGNITUDE_MINIMUM / 2,
                0.0,
                LOGARITHMIC_MAGNITUDE_MAXIMUM / 2,
                LOGARITHMIC_MAGNITUDE_MAXIMUM,
            ],
            [
                f"≤{LOGARITHMIC_MAGNITUDE_MINIMUM:g}",
                f"{LOGARITHMIC_MAGNITUDE_MINIMUM / 2:g}",
                "0",
                f"{LOGARITHMIC_MAGNITUDE_MAXIMUM / 2:g}",
                f"≥{LOGARITHMIC_MAGNITUDE_MAXIMUM:g}",
            ],
        ),
    ):
        plot_title = (
            f"Kneser's Natural Tetration - {plot_name} on the Riemann Sphere"
        )

        with log_step(f"Creating {plot_name.lower()}-colored Riemann sphere"):
            figure = create_sphere_figure(
                sphere_x,
                sphere_y,
                sphere_z,
                abscissae,
                tetration_values,
                color_values,
                colorscale,
                minimum,
                maximum,
                colorbar_title,
                tick_values,
                tick_text,
                plot_title,
            )

        save_sphere_plots(
            figure,
            f"tetration_riemann_sphere_{plot_name.lower()}",
            plot_title,
        )


if __name__ == "__main__":
    configure_logging()

    with log_step("Generating Riemann sphere plots"):
        main()
