![Automated testing](https://github.com/FerencBrickner/Kneser-tetration-via-Taylor-Horner-and-functional-iteration/actions/workflows/tests.yml/badge.svg?branch=master)

# Kneser's tetration

A numerical approximation of natural tetration for real and complex heights.

## It utilizes:
- Precomputed Kneser Taylor coefficients up to degree 100
- Horner's method for efficient polynomial evaluation
- Computational domain reduction to a centered fundamental strip
- Iterated exponential and logarithmic functions
- Numerically stable evaluation of log(1 + z) via the inverse hyperbolic tangent
- Singularity subtraction
- Padé approximants
- Additional expansion points around -3i and 3i
- Asymptotic expansion

## Supported domain
- Real heights greater than or equal to -2
- Complex heights with an imaginary component between -4.5 and 4.5

## Visualizations

### Phase
![Phase](heatmaps/kneser_phase.png)

### 3D Surface plot
![Surface_plot](surface_plots/tetration_3d_magnitude.png)

### Riemann sphere phase coloring of the Northern Hemisphere

![Riemann_sphere](riemann_sphere_plots/tetration_riemann_sphere_phase_north.png)

### Domain coloring
![Domain coloring](heatmaps/kneser_tetration.png)

### Polar grid
![Polar grid](heatmaps/kneser_polar_grid.png)

### Magnitude
![Magnitude](heatmaps/kneser_magnitude.png)

### Real component
![Real component](heatmaps/kneser_real_component.png)

### Imaginary component
![Imaginary component](heatmaps/kneser_imaginary_component.png)

### Sensitivity
![Sensitivity](heatmaps/kneser_sensitivity.png)

### Recurrence residual
![Recurrence residual](heatmaps/kneser_recurrence_residual.png)

### Cauchy–Riemann residual
![Cauchy–Riemann residual](heatmaps/kneser_cauchy_riemann_residual.png)

## Ideas
https://math.stackexchange.com/a/2308955

https://mizugadro.mydns.jp/PAPERS/2010vladie.pdf

https://tetrationforum.org/printthread.php?tid=221
