# Bottom-Up Dynamic Load Characterization of AI Data Centers Using Differential-Algebraic Equations

This repository contains the data pipeline, training scripts (GPU accelerated), and basic analysis tools for characterizing dynamic load models of **Black-Boxed large-scale AI Data Centers**. The workflow is designed to take raw time-domain simulation data (e.g., PSCAD exports) of the Black-Box, process it into trainable formats, derive, and parameterize Differential-Algebraic Equation models to deduce *interpretable* and *auditable* surrogates for the Black-Box, and analyze dynamic responses for potential system stability studies and load aggregation.

## Repository Structure

```text
DataCentCharDAE/
│
├── data/                           # Data directory (Raw and processed datasets)
│   ├── raw_pscad_export.csv        # Raw time-domain exports
│   └── processed_tensors.pt        # Cleaned tensor datasets saved by 01_data_preprocess.ipynb
│
├── results/                        # Output directory for training runs
│   └── best_model_weights.pt       # Saved model weights (i.e., final estimated parameters or intermediate solutions for hot start)
│
├── 01_data_preprocess.ipynb        # Jupyter notebook for data wrangling and tensor creation
├── 02_visualization_analysis.ipynb # Jupyter notebook for loading weights and plotting results
│
└── src/                            # Core Python modules
    ├── __init__.py                 # Makes 'src' a discoverable Python module
    ├── data_loader.py              # Custom Dataset/DataLoader definitions
    ├── dynamic_load_model.py       # Model architecture and dynamic equation definitions using PyTorch and torchdiffeq
    └── train.py                    # Main training loop
```

## Citation
If you *use* this code or find our work *helpful* in your research, please consider *citing* our paper:

> S. Viththarachchige, S. Rajendran, V. Aravinthan, and L. Karunaratne, "Bottom-Up Dynamic Load Characterization of AI Data Centers Using Differential-Algebraic Equations," in *2026 IEEE International Conference on Communications, Control, and Computing Technologies for Smart Grids (SmartGridComm)*, College Station, TX, USA, 2026.

**BibTeX:**
```bibtex
@inproceedings{sachinth2026bottomup,
  title={Bottom-{U}p {D}ynamic {L}oad {C}haracterization of {AI} {D}ata {C}enters {U}sing {D}ifferential-{A}lgebraic {E}quations},
  author={Viththarachchige, Sachinth and Rajendran, Sarangan and Aravinthan, Visvakumar and Karunaratne, Lilan},
  booktitle={2026 {IEEE} International Conference on Communications, Control, and Computing Technologies for Smart Grids ({SmartGridComm})},
  address={College {S}tation, {TX}, {USA}},
  year=2026
}
```

## Prerequisites
To execute the differentiable programming scripts and run the dynamic load characterization framework, you will need to set up your environment.

> **🔴 Recommended:** Create a virtual environment in `Python` and install the following dependencies:

```bash
# 1. (IMPORTANT) Install the core ODE solver library; the LATEST GitHub source is required to use the stiff-implicit solvers
pip install git+https://github.com/rtqichen/torchdiffeq torch
# 2. Install other dependencies
pip install pandas numpy matplotlib
```

## Quick Start

Follow this general workflow to process the raw data, train the DAE surrogate, and visualize. Ensure your **virtual environment is active** before starting. Also make sure to customize code to suit your own models (*e.g., depending on the chosen conventions and/or per-unitization*) before starting.

### 1. Data Preprocessing
First, convert the raw time-domain exports (e.g., from PSCAD) into cleaned PyTorch tensors ready for the differentiable ODE solver.

Open and run all cells in `01_data_preprocess.ipynb`. 
* **Input:** `data/raw_pscad_export.csv`
* **Output:** `data/processed_tensors.pt`

### 2. Train the DAE Surrogate
Once the data is processed, execute the main training loop to estimate the unknown internal parameters of the Black-Box model. 

Run the following command from the root directory:

```bash
python src/train.py \
    --data_path ./data/processed_tensors.pt \
    --save_dir ./results/ \
    --epochs 500
```
* **Output:** The optimized parameters will be saved as `results/best_model_weights.pt`.