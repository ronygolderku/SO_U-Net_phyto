# Southern Ocean chlorophyll U-Net

This repository contains the model-training code and figure-generation notebooks accompanying the manuscript “Satellite-driven explainable deep learning to investigate physical controls on Southern Ocean phytoplankton,” submitted to the *Journal of Machine Learning and Computation*. The notebooks in `Figures/` are used to plot the manuscript figures.

## Repository contents

- `U-Net Training/` — training and analysis code, including CNN and U-Net model definitions, configuration, and helper functions.
- `Figures/` — Jupyter notebooks (`figure1.ipynb` through `figure6.ipynb`) for generating manuscript plots.
- `Tables/` — supplementary table file.
- `environment.yaml` and `environment_202502.yaml` — Conda environment specifications.

## Training

The training code expects two NetCDF input files:

- `input_ds_sst_mld_ws_par_sla_masked_bathy_time_2003_2017.nc`
- `Same_grid_CHL_25km_masked_shallow_water_time2003_2017.nc`

These datasets are not included in this repository. Update `path.data_input` and `path.data_output` in `U-Net Training/config.yaml` to point to the directories containing them. Adjust the model, training dates, predictor variables, and output options there as needed.

Create the Conda environment and run the training entry point:

```bash
conda env create -f environment_202502.yaml
conda activate cnn-chloro
cd "U-Net Training"
python main.py
```

The code uses a CUDA GPU when available and otherwise runs on CPU. Hydra creates a run output directory; model weights, predictions, metrics, and plots are written there. `run_script.sh` runs `main.py` five times.

## Figure notebooks

Open the notebooks in `Figures/` with Jupyter and run their cells to regenerate the manuscript plots. Review notebook paths and data references and update them for your local environment before running. The source datasets and trained model outputs required by the notebooks are not included.
