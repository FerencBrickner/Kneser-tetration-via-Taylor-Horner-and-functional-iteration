import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
from plotly.express import imshow

from natural_tetration import compute_natural_tetration_via_kneser_method


def configure_logging(*, level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | " "%(levelname)-8s | " "%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logging.getLogger("kaleido").setLevel(logging.WARNING)
    logging.getLogger("choreographer").setLevel(logging.WARNING)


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


def generate_kneser_tetration_heatmaps() -> None:
    logging.info("Starting Kneser tetration heatmap generation.")

    _ = "defining the computational domain"

    with log_step("Defining configuration constants"):
        IMAGINARY_LIMIT: Final[float] = 1.2
        logging.info("IMAGINARY_LIMIT = %s", IMAGINARY_LIMIT)

        logging.info("Defining pixels per unit.")
        PIXELS_PER_UNIT: Final[int] = 512
        logging.info("PIXELS_PER_UNIT = %d", PIXELS_PER_UNIT)

        logging.info("Defining invalid ordinate color.")
        INVALID_COLOR: Final[tuple[float, float, float]] = (0.15, 0.15, 0.15)
        logging.info("INVALID_COLOR = %s", INVALID_COLOR)

        logging.info("Defining logarithmic floor.")
        LOGARITHMIC_FLOOR: Final[float] = 1e-16
        logging.info("LOGARITHMIC_FLOOR = %s", LOGARITHMIC_FLOOR)

        logging.info("Defining interactive HTML export configuration.")
        SAVE_INTERACTIVE_HTML: Final[bool] = True
        logging.info("SAVE_INTERACTIVE_HTML = %s", SAVE_INTERACTIVE_HTML)

        logging.info("Defining row logging interval.")
        ROW_LOG_INTERVAL: Final[int] = 1
        logging.info("ROW_LOG_INTERVAL = %d", ROW_LOG_INTERVAL)

        logging.info("Defining figure dimensions.")
        FIGURE_WIDTH: Final[int] = 2000
        FIGURE_HEIGHT: Final[int] = 900
        logging.info("FIGURE_WIDTH = %d", FIGURE_WIDTH)
        logging.info("FIGURE_HEIGHT = %d", FIGURE_HEIGHT)

        logging.info("Defining image export scale.")
        IMAGE_EXPORT_SCALE: Final[int] = 2
        logging.info("IMAGE_EXPORT_SCALE = %d", IMAGE_EXPORT_SCALE)

    with log_step("Defining the computational domain"):
        logging.info("Generating real abscissae within [-3, 3.5].")

        real_abscissae = np.linspace(
            -3, 3.5, int(6.5 * PIXELS_PER_UNIT) + 1
        )

        logging.info(
            "Generated %s real abscissae.",
            f"{len(real_abscissae):,}",
        )

        logging.info(
            "Generating imaginary abscissae within [%g, %g].",
            -IMAGINARY_LIMIT,
            IMAGINARY_LIMIT,
        )

        imaginary_abscissae = np.linspace(
            -IMAGINARY_LIMIT,
            IMAGINARY_LIMIT,
            2 * round(IMAGINARY_LIMIT * PIXELS_PER_UNIT) + 1,
        )

        imaginary_step_size = (
            2 * IMAGINARY_LIMIT / (len(imaginary_abscissae) - 1)
        )

        logging.info("Computing the total number of grid points.")

        total_number_of_grid_points = (
            len(real_abscissae) * len(imaginary_abscissae)
        )

        logging.info(
            "Computational grid dimensions: %d x %d.",
            len(real_abscissae),
            len(imaginary_abscissae),
        )
        logging.info(
            "Total number of grid points: %s.",
            f"{total_number_of_grid_points:,}",
        )
        logging.info("Real step size: %.12g.", 1 / PIXELS_PER_UNIT)
        logging.info("Imaginary step size: %.12g.", imaginary_step_size)

    _ = "preparing the output directory"

    with log_step("Preparing the output directory"):
        logging.info("Current working directory: %s", Path.cwd())

        output_directory = Path("heatmaps").resolve()

        logging.info("Output directory: %s", output_directory)
        logging.info("Creating output directory if it does not exist.")

        output_directory.mkdir(exist_ok=True)

        logging.info("Output directory is ready.")

    _ = "evaluating tetration throughout the computational domain"

    logging.info("Defining ordinate evaluation subroutine.")

    def compute_ordinate(abscissa: complex) -> complex:
        return complex(
            compute_natural_tetration_via_kneser_method(abscissa)
        )

    logging.info("Ordinate evaluation subroutine defined.")

    with log_step("Evaluating tetration throughout the computational domain"):
        evaluation_starting_time = perf_counter()

        logging.info("Allocating the complex ordinate array.")

        ordinates = np.empty(
            (len(imaginary_abscissae), len(real_abscissae)),
            dtype=np.complex128,
        )

        logging.info("Ordinate array shape: %s", ordinates.shape)
        logging.info("Ordinate array data type: %s", ordinates.dtype)
        logging.info(
            "Ordinate array memory consumption: %.3f MiB.",
            ordinates.nbytes / 1024**2,
        )

        logging.info("Commencing row-wise tetration evaluation.")

        for row_index, imaginary_abscissa in enumerate(imaginary_abscissae):
            row_number = row_index + 1
            row_starting_time = perf_counter()

            should_log_progress = (
                row_number == 1
                or row_number % ROW_LOG_INTERVAL == 0
                or row_number == len(imaginary_abscissae)
            )

            if should_log_progress:
                logging.info(
                    "Evaluating row %d/%d. Im(z) = %.9f.",
                    row_number,
                    len(imaginary_abscissae),
                    imaginary_abscissa,
                )

            ordinates[row_index] = np.fromiter(
                (
                    compute_ordinate(
                        complex(real_abscissa, imaginary_abscissa)
                    )
                    for real_abscissa in real_abscissae
                ),
                dtype=np.complex128,
                count=len(real_abscissae),
            )

            if should_log_progress:
                elapsed_time = perf_counter() - evaluation_starting_time

                completed_fraction = (
                    row_number / len(imaginary_abscissae)
                )

                estimated_remaining_time = (
                    elapsed_time / completed_fraction - elapsed_time
                )

                logging.info(
                    "Completed row %d/%d | "
                    "Progress: %.2f%% | "
                    "Evaluations: %s/%s | "
                    "Row duration: %.3f s | "
                    "Estimated remaining time: %.2f s.",
                    row_number,
                    len(imaginary_abscissae),
                    100 * completed_fraction,
                    f"{row_number * len(real_abscissae):,}",
                    f"{total_number_of_grid_points:,}",
                    perf_counter() - row_starting_time,
                    estimated_remaining_time,
                )

        logging.info("All grid points have been evaluated.")

        logging.info(
            "Average evaluation rate: %.2f ordinates per second.",
            total_number_of_grid_points
            / (perf_counter() - evaluation_starting_time),
        )

    _ = "validating the computed ordinates"

    with log_step("Validating the computed ordinates"):
        with np.errstate(over="ignore", invalid="ignore"):
            logging.info("Computing absolute values of complex ordinates.")

            magnitudes = np.abs(ordinates)

            logging.info("Magnitude array shape: %s", magnitudes.shape)

            logging.info("Constructing the ordinate validity mask.")

            validity_mask = (
                np.isfinite(ordinates) & np.isfinite(magnitudes)
            )

        number_of_valid_ordinates = np.count_nonzero(validity_mask)

        number_of_invalid_ordinates = (
            total_number_of_grid_points - number_of_valid_ordinates
        )

        logging.info(
            "Valid ordinates: %s.",
            f"{number_of_valid_ordinates:,}",
        )
        logging.info(
            "Invalid ordinates: %s.",
            f"{number_of_invalid_ordinates:,}",
        )
        logging.info(
            "Valid ordinate percentage: %.4f%%.",
            100 * number_of_valid_ordinates / total_number_of_grid_points,
        )

        logging.info("Replacing invalid complex ordinates with NaN.")

        ordinates[~validity_mask] = complex(np.nan, np.nan)

        logging.info("Replacing invalid magnitudes with NaN.")

        magnitudes[~validity_mask] = np.nan

        logging.info("Invalid ordinates and magnitudes have been masked.")

    _ = "defining the visualization and saving mechanism"

    logging.info("Defining the heatmap visualization and export subroutine.")

    def save_heatmap(
        values: np.ndarray,
        filename: str,
        title: str,
        color_scale: str | list | None = None,
        color_range: tuple[float, float] | None = None,
        color_label: str = "",
        horizontal_abscissae: np.ndarray = real_abscissae,
    ) -> None:
        with log_step(f"Generating and saving heatmap {filename}"):
            logging.info("Heatmap title: %s", title)
            logging.info("Heatmap filename: %s", filename)
            logging.info("Heatmap array shape: %s", values.shape)
            logging.info("Heatmap array data type: %s", values.dtype)
            logging.info("Heatmap color scale: %s", color_scale)
            logging.info("Heatmap color range: %s", color_range)
            logging.info("Heatmap color label: %s", color_label)

            logging.info(
                "Horizontal axis range: [%.9g, %.9g].",
                horizontal_abscissae[0],
                horizontal_abscissae[-1],
            )
            logging.info(
                "Vertical axis range: [%.9g, %.9g].",
                imaginary_abscissae[0],
                imaginary_abscissae[-1],
            )

            with log_step("Constructing the Plotly figure"):
                logging.info("Creating figure via plotly.express.imshow.")

                figure = imshow(
                    values,
                    x=horizontal_abscissae,
                    y=imaginary_abscissae,
                    origin="lower",
                    aspect="equal",
                    title=title,
                    labels={
                        "x": "Re(z)",
                        "y": "Im(z)",
                        "color": color_label,
                    },
                    color_continuous_scale=color_scale,
                    zmin=color_range[0] if color_range else None,
                    zmax=color_range[1] if color_range else None,
                )

                logging.info("Plotly figure constructed.")

            with log_step("Configuring the figure layout"):
                logging.info("Applying the plotly_white template.")
                logging.info("Plot background color: rgb(38, 38, 38).")
                logging.info(
                    "Figure dimensions: %d x %d.",
                    FIGURE_WIDTH,
                    FIGURE_HEIGHT,
                )

                figure.update_layout(
                    template="plotly_white",
                    plot_bgcolor="rgb(38, 38, 38)",
                    width=FIGURE_WIDTH,
                    height=FIGURE_HEIGHT,
                )

                logging.info("Figure layout configured.")

            if SAVE_INTERACTIVE_HTML:
                with log_step("Saving interactive HTML heatmap"):
                    html_output_path = output_directory / f"{filename}.html"

                    logging.info("HTML output path: %s", html_output_path)
                    logging.info("Writing interactive HTML visualization.")

                    figure.write_html(html_output_path)

                    logging.info(
                        "Interactive HTML heatmap successfully saved."
                    )

                    logging.info(
                        "HTML file size: %.3f MiB.",
                        html_output_path.stat().st_size / 1024**2,
                    )
            else:
                logging.info(
                    "Skipping HTML export because "
                    "SAVE_INTERACTIVE_HTML is False."
                )

            with log_step("Saving static PNG heatmap"):
                png_output_path = output_directory / f"{filename}.png"

                logging.info("PNG output path: %s", png_output_path)
                logging.info("Image export scale: %d", IMAGE_EXPORT_SCALE)

                logging.info(
                    "PNG resolution: %d x %d.",
                    FIGURE_WIDTH * IMAGE_EXPORT_SCALE,
                    FIGURE_HEIGHT * IMAGE_EXPORT_SCALE,
                )

                logging.info("Rendering and writing the PNG image.")

                figure.write_image(
                    png_output_path,
                    scale=IMAGE_EXPORT_SCALE,
                )

                logging.info("Static PNG heatmap successfully saved.")

                logging.info(
                    "PNG file size: %.3f MiB.",
                    png_output_path.stat().st_size / 1024**2,
                )

    logging.info("Heatmap visualization and export subroutine defined.")

    _ = "defining logarithmic transformations"

    logging.info("Defining logarithmic transformation subroutines.")

    def logarithmic_magnitude(values: np.ndarray) -> np.ndarray:
        with log_step("Computing logarithmic magnitude"):
            logging.info("Input array shape: %s", values.shape)

            with np.errstate(over="ignore", invalid="ignore"):
                logging.info("Computing absolute values.")

                absolute_values = np.abs(values)

                logging.info(
                    "Applying logarithmic floor of %s.",
                    LOGARITHMIC_FLOOR,
                )
                logging.info("Computing base-10 logarithmic magnitudes.")
                logging.info("Masking non-finite absolute values.")

                result = np.where(
                    np.isfinite(absolute_values),
                    np.log10(
                        np.maximum(absolute_values, LOGARITHMIC_FLOOR)
                    ),
                    np.nan,
                )

            logging.info("Logarithmic magnitude array shape: %s", result.shape)

            return result

    def signed_logarithm(values: np.ndarray) -> np.ndarray:
        with log_step("Computing signed logarithm"):
            logging.info("Input array shape: %s", values.shape)

            logging.info(
                "Applying sign(x) * log10(1 + abs(x))."
            )

            result = (
                np.sign(values) * np.log1p(np.abs(values)) / np.log(10)
            )

            logging.info("Signed logarithm array shape: %s", result.shape)

            return result

    logging.info("Logarithmic transformation subroutines defined.")

    _ = "computing the phase and logarithmic magnitude"

    with log_step("Computing phase and logarithmic magnitude"):
        logging.info("Computing complex phases in radians.")

        phases = np.angle(ordinates)

        logging.info("Phase array shape: %s", phases.shape)

        logging.info("Converting phases to normalized HSV hues.")

        hues = np.where(
            validity_mask,
            (phases / (2 * np.pi)) % 1,
            0,
        )

        logging.info("Hue array shape: %s", hues.shape)

        logging.info("Computing base-2 logarithmic magnitudes.")

        logarithmic_magnitudes = np.log2(
            np.where(validity_mask & (magnitudes > 0), magnitudes, 1)
        )

        logging.info(
            "Logarithmic magnitude array shape: %s",
            logarithmic_magnitudes.shape,
        )

    _ = "performing vectorized HSV to RGB conversion"

    with log_step("Performing vectorized HSV to RGB conversion"):
        logging.info("Constructing full-saturation RGB colors.")
        logging.info("Clipping RGB components to the interval [0, 1].")

        hue_rgb = np.clip(
            np.abs(
                (6 * hues[..., None] + np.array([0, 4, 2])) % 6 - 3
            ) - 1,
            0,
            1,
        )

        logging.info("Hue RGB array shape: %s", hue_rgb.shape)
        logging.info(
            "Hue RGB array memory consumption: %.3f MiB.",
            hue_rgb.nbytes / 1024**2,
        )

    logging.info("Defining the RGB computation subroutine.")

    def compute_rgb(brightness: np.ndarray) -> np.ndarray:
        with log_step("Computing the final RGB array"):
            logging.info("Brightness array shape: %s", brightness.shape)

            logging.info("Applying brightness to RGB colors.")

            rgb_array = hue_rgb * brightness[..., None]

            logging.info(
                "Applying invalid color %s to invalid ordinates.",
                INVALID_COLOR,
            )

            rgb_array[~validity_mask] = INVALID_COLOR

            logging.info("Coloring zero ordinates black.")

            rgb_array[validity_mask & (magnitudes == 0)] = 0

            logging.info("Scaling RGB components to [0, 255].")
            logging.info("Converting RGB array to uint8.")

            rgb_array = (rgb_array * 255).astype(np.uint8)

            logging.info("Final RGB array shape: %s", rgb_array.shape)
            logging.info("Final RGB array data type: %s", rgb_array.dtype)

            return rgb_array

    logging.info("RGB computation subroutine defined.")

    _ = "generating conventional domain coloring"

    with log_step("Generating conventional domain coloring"):
        logging.info("Computing periodic logarithmic brightness.")
        logging.info("Brightness range: [0.3, 1.0].")

        brightness = 0.3 + 0.7 * (logarithmic_magnitudes % 1)

        logging.info("Brightness computation completed.")

        save_heatmap(
            compute_rgb(brightness),
            "kneser_tetration",
            "Complex Kneser tetration",
        )

    _ = "generating polar grid domain coloring"

    with log_step("Generating polar grid domain coloring"):
        logging.info("Computing radial contours.")
        logging.info("Radial contours correspond to powers of two.")

        radial_contours = (
            0.5 + 0.5 * np.cos(2 * np.pi * logarithmic_magnitudes)
        ) ** 8

        logging.info("Radial contour array shape: %s", radial_contours.shape)

        logging.info("Computing angular contours.")
        logging.info("Number of angular rays: 12.")

        angular_contours = (
            0.5 + 0.5 * np.cos(24 * np.pi * hues)
        ) ** 8

        logging.info("Angular contour array shape: %s", angular_contours.shape)

        logging.info("Combining radial and angular contours.")

        brightness = 1 - 0.8 * np.maximum(
            radial_contours,
            angular_contours,
        )

        logging.info("Polar grid brightness computation completed.")

        save_heatmap(
            compute_rgb(brightness),
            "kneser_polar_grid",
            "Kneser tetration - Polar grid",
        )

    _ = "generating the magnitude heatmap"

    with log_step("Generating the magnitude heatmap"):
        logging.info("Computing logarithmic magnitudes for visualization.")

        save_heatmap(
            logarithmic_magnitude(ordinates),
            "kneser_magnitude",
            "Kneser tetration - Logarithmic magnitude",
            "Viridis",
            (-6, 6),
            "log10(|T(z)|)",
        )

    _ = "generating the phase heatmap"

    with log_step("Generating the phase heatmap"):
        logging.info("Defining the cyclic phase color scale.")

        PHASE_COLOR_SCALE: Final[list[list[float | str]]] = [
            [0, "#00ffff"],
            [1 / 6, "#0000ff"],
            [1 / 3, "#ff00ff"],
            [1 / 2, "#ff0000"],
            [2 / 3, "#ffff00"],
            [5 / 6, "#00ff00"],
            [1, "#00ffff"],
        ]

        logging.info("PHASE_COLOR_SCALE = %s", PHASE_COLOR_SCALE)

        logging.info("Masking phases of zero and invalid ordinates.")

        masked_phases = np.where(magnitudes > 0, phases, np.nan)

        logging.info("Masked phase array shape: %s", masked_phases.shape)

        save_heatmap(
            masked_phases,
            "kneser_phase",
            "Kneser tetration - Phase",
            PHASE_COLOR_SCALE,
            (-np.pi, np.pi),
            "arg(T(z))",
        )

    _ = "generating the real component heatmap"

    with log_step("Generating the real component heatmap"):
        logging.info("Extracting real components of complex ordinates.")
        logging.info("Applying signed logarithmic scaling.")

        save_heatmap(
            signed_logarithm(ordinates.real),
            "kneser_real_component",
            "Kneser tetration - Real component",
            "RdBu_r",
            (-6, 6),
            "Signed log10",
        )

    _ = "generating the imaginary component heatmap"

    with log_step("Generating the imaginary component heatmap"):
        logging.info("Extracting imaginary components of complex ordinates.")
        logging.info("Applying signed logarithmic scaling.")

        save_heatmap(
            signed_logarithm(ordinates.imag),
            "kneser_imaginary_component",
            "Kneser tetration - Imaginary component",
            "RdBu_r",
            (-6, 6),
            "Signed log10",
        )

    _ = "approximating the partial derivatives"

    with log_step("Approximating the partial derivatives"):
        logging.info("Using NumPy finite-difference gradient approximation.")
        logging.info("Real step size: %.12g.", 1 / PIXELS_PER_UNIT)
        logging.info("Imaginary step size: %.12g.", imaginary_step_size)

        with np.errstate(over="ignore", invalid="ignore"):
            imaginary_partial_derivative, real_partial_derivative = np.gradient(
                ordinates,
                imaginary_step_size,
                1 / PIXELS_PER_UNIT,
            )

        logging.info(
            "Real partial derivative array shape: %s",
            real_partial_derivative.shape,
        )
        logging.info(
            "Imaginary partial derivative array shape: %s",
            imaginary_partial_derivative.shape,
        )
        logging.info("Both partial derivatives have been approximated.")

    _ = "generating the sensitivity heatmap"

    with log_step("Generating the sensitivity heatmap"):
        logging.info("Computing logarithmic derivative magnitudes.")

        save_heatmap(
            logarithmic_magnitude(real_partial_derivative),
            "kneser_sensitivity",
            "Kneser tetration - Derivative magnitude",
            "Inferno",
            (-3, 8),
            "log10(|T'(z)|)",
        )

    _ = "computing the normalized recurrence residual"

    with log_step("Computing the normalized recurrence residual"):
        logging.info("Verifying the tetration recurrence T(z + 1) = exp(T(z)).")
        logging.info("Horizontal grid shift: %d pixels.", PIXELS_PER_UNIT)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logging.info("Extracting actual shifted ordinates T(z + 1).")

            actual_shifted_ordinates = ordinates[:, PIXELS_PER_UNIT:]

            logging.info(
                "Actual shifted ordinate array shape: %s",
                actual_shifted_ordinates.shape,
            )

            logging.info("Computing expected shifted ordinates exp(T(z)).")

            expected_shifted_ordinates = np.exp(
                ordinates[:, :-PIXELS_PER_UNIT]
            )

            logging.info(
                "Expected shifted ordinate array shape: %s",
                expected_shifted_ordinates.shape,
            )

            logging.info("Computing recurrence normalization factors.")

            normalization_factor = np.maximum(
                1,
                np.maximum(
                    np.abs(actual_shifted_ordinates),
                    np.abs(expected_shifted_ordinates),
                ),
            )

            logging.info("Normalization factors computed.")

            logging.info("Computing normalized recurrence deviations.")
            logging.info("Masking non-finite normalization factors.")

            recurrence_residual = np.where(
                np.isfinite(normalization_factor),
                np.abs(
                    actual_shifted_ordinates / normalization_factor
                    - expected_shifted_ordinates / normalization_factor
                ),
                np.nan,
            )

            logging.info(
                "Recurrence residual array shape: %s",
                recurrence_residual.shape,
            )

    with log_step("Generating the recurrence residual heatmap"):
        logging.info("Computing logarithmic recurrence residuals.")

        save_heatmap(
            logarithmic_magnitude(recurrence_residual),
            "kneser_recurrence_residual",
            "Kneser tetration - Recurrence residual",
            "Inferno",
            (-16, 0),
            "log10(residual)",
            real_abscissae[:-PIXELS_PER_UNIT],
        )

    _ = "computing the normalized Cauchy-Riemann residual"

    with log_step("Computing the normalized Cauchy-Riemann residual"):
        logging.info("Evaluating the identity dT/dy = i * dT/dx.")

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logging.info("Computing derivative normalization factors.")

            normalization_factor = np.maximum(
                1,
                np.maximum(
                    np.abs(real_partial_derivative),
                    np.abs(imaginary_partial_derivative),
                ),
            )

            logging.info("Derivative normalization factors computed.")

            logging.info("Computing normalized Cauchy-Riemann deviations.")
            logging.info("Masking non-finite normalization factors.")

            cauchy_riemann_residual = np.where(
                np.isfinite(normalization_factor),
                np.abs(
                    imaginary_partial_derivative / normalization_factor
                    - 1j * real_partial_derivative / normalization_factor
                ),
                np.nan,
            )

            logging.info(
                "Cauchy-Riemann residual array shape: %s",
                cauchy_riemann_residual.shape,
            )

    with log_step("Generating the Cauchy-Riemann residual heatmap"):
        logging.info("Computing logarithmic Cauchy-Riemann residuals.")

        save_heatmap(
            logarithmic_magnitude(cauchy_riemann_residual),
            "kneser_cauchy_riemann_residual",
            "Kneser tetration - Cauchy-Riemann residual",
            "Inferno",
            (-16, 0),
            "log10(residual)",
        )

    logging.info("All nine Kneser tetration heatmaps generated successfully.")
    logging.info("Output directory: %s", output_directory)


if __name__ == "__main__":
    configure_logging()

    script_starting_time = perf_counter()

    logging.info("Starting Kneser tetration visualization script.")

    try:
        generate_kneser_tetration_heatmaps()

    except KeyboardInterrupt:
        logging.info("Script interrupted by the user.")
        raise

    except Exception:
        logging.exception("Script execution failed.")
        raise

    else:
        logging.info("Script execution completed successfully.")

    finally:
        logging.info(
            "Ending script. Total execution time: %.3f seconds.",
            perf_counter() - script_starting_time,
        )