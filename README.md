# AI-Profiles

AI-Profiles is a set of Python experiments for detecting clouds in lidar profiles from [A-Profiles](https://github.com/AugustinMortier/a-profiles). The workflow combines a convolutional autoencoder with unsupervised clustering to extract pixel-level features and separate clouds from molecules, aerosols, and noise.

## Features

- Train a convolutional autoencoder on lidar profile images.
- Extract encoded features from lidar images.
- Cluster pixels with K-Means or DBSCAN.
- Group clusters into cloud and non-cloud categories.
- Overlay cluster predictions on attenuated backscatter profiles.
- Generate training and validation datasets from NetCDF data.

## Example results

### Autoencoder training

![Autoencoder training](images/autoencoder_training.png)

### Deep embedded clustering

![Deep embedded clustering result](images/output/20240702-0-100-20000-0000001-A.png)

Example profile: `0-100-20000-0000001-A`, 2 July 2024.

More background and methodology are available in the [project presentation](https://docs.google.com/presentation/d/1z6y5nCokZjAGNgXZBGeQyZ3vgjH6tkwxM01Jh9Wl1VQ/edit?usp=sharing).

## Project structure

```text
dec/               Autoencoder and clustering experiments
images/training/   Training images generated from lidar profiles
images/validation/ Validation images generated from lidar profiles
images/k-training/ Additional image set used to train the cluster model
images/output/     Generated clustering visualizations
playground/        Standalone clustering experiments
pyproject.toml     Python dependencies and project metadata
poetry.lock        Locked dependency versions
```

The main scripts and their roles are:

| Script | Purpose |
| --- | --- |
| `dec/plot_rcs.py` | Creates lidar profile images from A-Profiles NetCDF files. |
| `dec/encoder.py` | Trains the convolutional autoencoder and saves `dec/encoder.dev.keras`. |
| `dec/kmeans.py` | Encodes images and fits an eight-cluster K-Means model. |
| `dec/dbscan.py` | Prototyping script for pixel clustering with DBSCAN. |
| `dec/cluster_file.py` | Encodes one profile and visualizes cloud-cluster categories. |
| `dec/raw_cluster_file.py` | Produces an unmerged, raw cluster visualization. |

## Requirements

- Python 3.10
- Poetry
- TensorFlow
- Scientific Python stack including xarray, NumPy, SciPy, scikit-learn, scikit-image, Matplotlib, and joblib

The complete dependency list is defined in [pyproject.toml](pyproject.toml).

## Installation

Clone the repository and install the locked dependencies:

```bash
git clone https://github.com/AugustinMortier/ai-profiles.git
cd ai-profiles
poetry install
poetry shell
```

## Data layout

Several scripts expect A-Profiles NetCDF files in a sibling `data/` directory:

```text
<workspace>/
├── ai-profiles/
└── data/
    └── YYYY/MM/DD/AP_<station>-YYYY-MM-DD.nc
```

The scripts use the `attenuated_backscatter_0` variable, transform it with a logarithmic scale, and clip values to `[-2, 2]` for visualization and encoding.

The repository already includes example image datasets and trained artifacts such as:

- `dec/encoder.keras`
- `dec/encoder.dev.keras`
- `dec/kmeans.pkl`
- `dec/kmeans.dev.pkl`
- `dec/checkpoints.weights.h5`

## Basic workflow

Run the scripts from the repository root. Paths and experiment settings are currently defined directly in each script and must be edited manually.

1. Generate profile images:

   ```bash
   python dec/plot_rcs.py
   ```

   This script reads a date range and station data from `../data`, filters 1064 nm profiles, and writes PNG images under `images/validation/` by default.

2. Train the autoencoder:

   ```bash
   python dec/encoder.py
   ```

   Training reads grayscale images from `images/training/` and `images/validation/`, resizes them to `256 x 512`, and saves the encoder to `dec/encoder.dev.keras`.

3. Train the K-Means cluster model:

   ```bash
   python dec/kmeans.py
   ```

   This script encodes `images/k-training/` and saves the fitted model as `dec/kmeans.dev.pkl`.

4. Cluster a profile:

   ```bash
   python dec/cluster_file.py
   ```

   Set the NetCDF date, station, data path, model paths, and output behavior near the top of the script before running it.

## Configuration notes

- The scripts use fixed paths and station identifiers; they do not provide a stable command-line interface yet.
- `cluster_file.py` maps some K-Means labels to clouds and others to molecules, aerosols, noise, or unclassified pixels.
- Generated images are saved under `images/output/` when `savefig` is enabled.
- Some scripts contain alternate or developmental names such as `encoder.dev.keras` and `kmeans.dev.pkl`.

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
