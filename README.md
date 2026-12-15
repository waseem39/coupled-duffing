# Regime classification in coupled Duffing oscillators

Explore regular, chaotic and hyperchaotic motion in two coupled, periodically driven Duffing oscillators. The first oscillator is forced directly. The second responds through coupling.

**Start with [Quickstart.ipynb](Quickstart.ipynb).** Open it in [Google Colab](https://colab.research.google.com/) and run all cells. Three embedded trajectories illustrate the labels and phase portraits. No release downloads or model weights are needed for this demo.

![Hyperchaotic example showing the last 500 displacement samples and all 3000 phase points](examples/phase.png)

## Choose a workflow

| Goal | Entry point | Inputs |
|---|---|---|
| Inspect the three examples | [Quickstart](Quickstart.ipynb) | Embedded data, NumPy and Matplotlib |
| Read the original results | [Study notebook](Duffing_Study.ipynb) | Saved outputs in the notebook |
| Verify results and rerun inference | Study notebook, cells 1–23 and 26 | Both release ZIPs |
| Generate new simulations | [Numerical workflow](#fresh-simulations) | Source and calibration bank in this repository |
| Repeat training and evaluation including the historical predictor | Study notebook, cell 25 after setup | Both ZIPs, including historical weights and scalers |

## Study data

The study reports 12,288 accepted trajectories grouped by parameter family. The repository sample contains three observations only. Obtain the complete files from **Releases** on the repository page. If either asset is missing, the full replay is unavailable for that version.

| Partition | Trajectories |
|---|---:|
| Training | 7,040 |
| Validation | 1,600 |
| In-distribution test | 1,600 |
| Unseen coupling | 1,536 |
| Unseen damping | 512 |

Download both files from the same release and keep the filenames unchanged.

- `Duffing_Diverse_Long_Main_Data.zip` contains the main observations and part of the numerical evidence.
- `Duffing_Diverse_Long_Study_Results.zip` supplies the unseen observations, remaining evidence, scripts, fitted weights, tables and figures.

Check the release hashes with `sha256sum -c SHA256SUMS.txt` on Linux. Load only trusted checkpoints. In Colab, upload the notebook and select both ZIP files when cell 2 prompts. It stores the extracted study in Google Drive under `MyDrive/CoupledDuffing/v1`. For another version, choose a clean directory. On Linux, put both ZIPs beside the notebook and start Jupyter there. Cell 3 checks the file and checkpoint hashes. Replay runs the Python modules extracted from the release. A fresh run uses a separate directory and can require substantial CPU time and storage.

## Fresh simulations

Use Linux or WSL with Python 3.12. The training driver imports POSIX fcntl. The supplied environment recorded Python 3.12.14 and PyTorch 2.8.0+cpu. The requirements reproduce the supplied version list with PyTorch added. For local notebook use, install JupyterLab separately.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir work
cp -r src/. work/
cd work
python validate_numerics.py
python generate_dataset.py 3
python prepare_data.py
```

Proceed only after numerical validation passes. The argument 3 selects the worker count. The validation bank is for calibration only. Keep the work directory for resumption. Use a new one after protocol changes. Full evaluation of the historical comparator needs additional assets from the results ZIP.

## Data dictionary and methods

Each row of [sample.npz](examples/sample.npz) preserves its original identifier and split. Load with `numpy.load("examples/sample.npz", allow_pickle=False)`. Source blocks matched the original main-data SHA-256 manifest. These illustrative cases cannot be used to estimate classifier performance.

| Key | Shape per observation | Meaning |
|---|---|---|
| X_long | 3000 × 4 | Displacement and velocity in order x1, v1, x2, v2 at intervals of 0.1 model units |
| X_features | 3 × 18 | Features for nested windows of 500, 1500 and 3000 points ending together |
| y | scalar | 0 regular, 1 chaotic, 2 hyperchaotic |
| lyapunov | 4 | Finite-time exponents for numerical labeling |
| parameters, initial_state | 8 and 4 | Physical parameters and initial conditions |
| sample_id, physical_group_id, role | strings | Observation, parameter group and split |

See the [schema](src/CLASS_LABELS_AND_SCHEMA.json) and [protocol](src/protocol.py). The [solver](src/numerics.py) evolves the state and tangent equations with RK4 and QR reorthogonalization. [Generation](src/generate_dataset.py) checks agreement at steps 0.01 and 0.005. Labels count positive exponents above 0.002, capped at two, and require consistency at 0.001 and 0.004. These are finite-time classifications. The spectral labels are excluded from neural inputs.

[Models](src/models.py) · [Training](src/learning.py) · [Study plan](src/study_plan.json) · [Evaluation](src/evaluate_study.py) · [Interpretation](src/interpretation.py)

## Version and provenance

The public notebook retains supplied outputs and omits editorial correspondence. The demo was run separately. For reproducibility, cite the paper and record the repository URL, release tag and commit used. See [release preparation](PUBLISH.md) for the maintainer workflow.
