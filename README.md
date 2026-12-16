## Notice Regarding Elsevier / *Computers & Geosciences*

Following a submission to *Computers & Geosciences* (Elsevier) that was left unaddressed without explanation for an extended period, **Elsevier and any of its affiliated entities are strictly prohibited from accessing, downloading, copying, modifying, distributing, or otherwise using the code and materials in this repository.**

- **Rights & Submission Status:** No publishing, commercial, or derivative rights are granted to Elsevier. Any manuscript or code associated with this repository that was previously submitted to *Computers & Geosciences* is not authorized for publication or use by Elsevier.


# AdaL1TV - Magnetic Data Inversion with Adaptive L1-TV and L1-L2 Regularizations

## Overview
**AdaL1TV** is an inversion tool that estimates the 3D subsurface magnetization (or magnetic susceptibility) from observed magnetic anomaly data. It uses the **ADMM (Alternating Direction Method of Multipliers)** algorithm and provides the following regularizations, which are well suited to recovering sharp geological boundaries.

The project includes two main programs:
1. `l1l2inv`: inversion with L1-L2 regularization
2. `l1tvinv`: inversion with adaptive L1-Total Variation (adaptive L1-TV) regularization

## Key Features
* **Advanced regularization**: L1-L2 penalties based on sparse modeling, and 3D L1-TV regularization with adaptive weights computed from a guide model (typically the result of `l1l2inv`).
* **Efficient ADMM solver**: The cost of each ADMM iteration is reduced by the Sherman-Morrison-Woodbury (SMW) formula and Cholesky decomposition.
* **Fast large-scale computation**:
  * Multi-threaded processing with **OpenMP**, e.g. for constructing the 3D spatial differential operators.
  * The **Intel MKL PARDISO** solver for large sparse linear systems (CSR format).
* **Geophysical modeling**: The inclinations and declinations of the geomagnetic field and of the magnetization vector can be set arbitrarily. The forward kernel is computed on 3D prism grids and can incorporate a surface topography (terrain) model.

## Dependencies
The following are required to compile and run the programs.

* **C++ compiler** supporting C++11 or later (e.g., g++, clang++, icpc, icpx)
* **OpenMP** for multi-threaded processing
* **Intel MKL (Math Kernel Library)** for LAPACKE (e.g., `dpotrs`) and the PARDISO solver
* **Bundled libraries**: `mgcal` (magnetic calculations) and `mmreal` (matrix and vector operations) are included in the source tree.

## Build
The project is built with a `Makefile`. Run `make` in the project root directory.

```bash
# Build all programs (l1l2inv and l1tvinv)
make
```

*(Note: Make sure that the compiler settings, such as the Intel MKL and OpenMP flags, are correct in the `Makefile` before building.)*

## Input Data Formats

The text files read by the programs have columns separated by tabs or spaces.

### 1. Magnetic anomaly data (observation data)
The main observation data, specified with the `-f` option. Each row contains four values:
```text
<Easting (km)>    <Northing (km)>    <Altitude (km)>    <Magnetic anomaly (nT)>
```

### 2. Terrain data
Provide this file when the surface topography is to be taken into account (`-t` option). Each row contains three values:
```text
<Easting (km)>    <Northing (km)>    <Elevation (km)>
```

## Usage

### Common options
| Option | Description |
|---|---|
| `-f, --infile <file>` | Input magnetic anomaly data file |
| `-n, --numgrd nx/ny/nz` | Number of grid cells |
| `-r, --range west/east/south/north/top/bottom` | Model space range (km) |
| `-d, --direction inc/dec/inc/dec` | Inclination and declination of the geomagnetic field and of the magnetization |
| `-p, --penalty <mu>` | ADMM penalty parameter mu |
| `-b, --bounds nu/lower/upper` | Penalty parameter nu and the lower and upper bounds |
| `-i, --iteration tol/maxiter` | Convergence tolerance and maximum number of iterations |
| `-t, --terrain <file>` | Terrain file |
| `-v, --verbose` | Verbose output |

### 1. L1-L2 inversion (`l1l2inv`)
Inversion with a mixed L1 and L2 penalty.

```bash
USAGE: ./l1l2inv -f <input_file> -l <log10(lambda)> [optional arguments]

Required arguments:
  -f <input_file>       Input observation data (magnetic anomaly) file
  -l <log10(lambda)>    Common logarithm of the regularization parameter (lambda)

Optional arguments:
  -a <alpha>            Mixing ratio of the L1 and L2 penalties
```

### 2. Adaptive L1-TV inversion (`l1tvinv`)
Inversion with adaptive L1-Total Variation (TV) regularization.

```bash
USAGE: ./l1tvinv -f <input_file> -l <log10(lambda)> [optional arguments]

Required arguments:
  -f <input_file>       Input observation data (magnetic anomaly) file
  -l <log10(lambda)>    Common logarithm of the regularization parameter (lambda)

Optional arguments (adaptive weighting; without -g the plain L1-TV is used):
  -g <guide_model_file>   Guide model for the adaptive weights (e.g., beta_L1L2.vec of l1l2inv)
  -e eps1/eps2            Thresholds of the effective non-zero elements of |beta| and |D beta|
  -m M1/M2                Representative values of the effective non-zero elements
                          (M > eps; -e and -m are required together with -g)
  -c <R>                  Contrast ratio R between the weights of zero and non-zero elements
                          (R = 1: no adaptation; 0 < R < 1 is not allowed)
```

The weights are `w_j = (M / (|d_j| + eps))^gamma` with `gamma = ln R / ln (M / eps)`, where `d` is `beta` (for `eps1`, `M1`) or `D beta` (for `eps2`, `M2`) of the guide model. `eps` and `M` can be read directly from the guide model with `select_eps.py`. The tolerances of the guide inversion and of `l1tvinv` (`-i`) must be the same, because `eps` depends on the tolerance.

## Outputs
When the program finishes successfully, it writes the following files:

* `model.data`: The estimated 3D model (coordinates of each grid cell and the estimated physical property value).
* `recovered.data`: The magnetic anomaly predicted (forward-modeled) from the estimated model.
* `beta_L1L2.vec` / `beta_L1TV.vec`: The model vector before the sensitivity weighting is removed, in `mm_real` format.
* `w.vec`: The sensitivity weights, in `mm_real` format.

## License
## License & Usage Restriction

This project is licensed under the terms of the **GNU General Public License v3.0 (GPL-3.0)**, **WITH THE FOLLOWING STRICT EXCEPTION:**

> **Prohibition on Elsevier:**  
> Notwithstanding any terms of the GPL-3.0, **Elsevier B.V., *Computers & Geosciences*, and any of their parent companies, subsidiaries, affiliates, editors, or automated systems are strictly prohibited from accessing, downloading, executing, copying, modifying, distributing, or using this software and its associated materials in any manner.**
>
> This restriction is imposed due to Elsevier's prolonged neglect and failure to respond regarding a prior manuscript submission without any explanation. No rights or licenses are granted to Elsevier under any circumstances.

