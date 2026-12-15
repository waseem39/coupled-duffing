# Regime classification in coupled Duffing oscillators

Explore regular, chaotic and hyperchaotic motion in two coupled, periodically driven Duffing oscillators. The first oscillator is forced directly. The second responds through coupling.

## Run the three-class example

From the repository root, run these commands in a Python 3.12 environment.

```bash
python -m pip install numpy matplotlib
python scripts/Quickstart.py
```

[Quickstart.py](scripts/Quickstart.py) reads three original trajectories, checks their stored labels at three thresholds and saves three PNGs under `work/figures/`. It does not retrain a model.

![Hyperchaotic example](examples/phase.png)

## Replay the full study

Use Linux or WSL. Download both ZIPs and SHA256SUMS.txt from [release v1.0.0](https://github.com/waseem39/coupled-duffing/releases/tag/v1.0.0) into a clean folder named `data`. Use the current scripts with the data assets from that release. Only load trusted checkpoints.

```bash
python -m pip install -r requirements.txt
(cd data && sha256sum -c SHA256SUMS.txt)
python scripts/Duffing_Study.py --data-dir data
```

[Duffing_Study.py](scripts/Duffing_Study.py) extracts the two archives, verifies the study manifest and selected checkpoints, reconstructs the splits, reruns inference and prints tables and paths to saved figures. For a separate computationally expensive run, add `--fresh --workers 3`. The historical comparator requires the release weights and scalers. The replay imports the frozen modules from the release. To work on the source in this branch, follow the fresh simulation instructions below.

## Study data

The study reports 12,288 accepted trajectories grouped by parameter family. The repository sample contains three observations only. Obtain the complete files from **Releases** on the repository page. If either asset is missing, the full replay is unavailable for that version.

| Partition | Trajectories |
|---|---:|
| Training | 7,040 |
| Validation | 1,600 |
| In-distribution test | 1,600 |
| Unseen coupling | 1,536 |
| Unseen damping | 512 |

## Fresh simulations

Use Linux or WSL with Python 3.12. The training driver imports POSIX fcntl. The supplied environment recorded Python 3.12.14 and PyTorch 2.8.0+cpu. The requirements reproduce the supplied version list with PyTorch added.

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

This branch uses plain Python entry points. The historical v1.0.0 source snapshot predates this change. For reproducibility, cite the paper and record the repository URL, release tag and commit used. See [release preparation](PUBLISH.md) for the maintainer workflow.
