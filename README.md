# Measuring the Robustness of a Cancer Detector CNN

**Contributor:** RohanCastillo ([@RohanCastillo](https://github.com/RohanCastillo))

## Purpose

When breast cancer spreads, it usually reaches the nearby lymph nodes first. Pathologists check those nodes under a microscope, and whether cancer is found there sets the cancer's stage and guides treatment. This is slow, small metastases are easy to miss, and a model trained on one hospital's slides can fail on another hospital's scanner or stain.

This project trains a convolutional neural network (CNN) to detect tumor tissue in small patches of scanned lymph-node slides, and then measures how robust it is. It uses PatchCamelyon (PCam), 327,680 color patches of 96x96 pixels, each labeled as tumor if its center 32x32 region contains tumor. The project:

- compares the CNN with a simple non-ML baseline (nuclear-stain density in the patch center);
- tests how the CNN holds up when images change in hue, saturation, blur, and noise;
- explains its decisions with Integrated Gradients attribution maps, including how much it relies on the labeled center;
- reports final results on the held-out test set and exports the model to ONNX with input and output checks.

The model was trained with only flip and rotation augmentation, so this is the first stage of the work: it measures robustness before any training aimed at improving it.

**Main results** (mean ± standard deviation over three training seeds):

| Split | ROC-AUC | Sensitivity at a 5% false-positive rate |
|---|---|---|
| Validation | 0.965 ± 0.000 | 85.4% ± 1.0% |
| Test | 0.907 ± 0.020 | 74.1% ± 3.0% |
| Baseline (validation) | 0.557 | 0.6% |

The test slides come from a separate batch, and the model finds fewer tumors there. It is most fragile to small color changes and to blur. The full report, with every step, is in [notebooks/pcam_robustness.ipynb](notebooks/pcam_robustness.ipynb).

## Usage Instructions

### Clone

```bash
git clone https://github.com/RohanCastillo/practical-ai-final.git
cd practical-ai-final
```

### Install

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13. By default it installs the CPU-only build of PyTorch.

```bash
uv sync
```

On a machine with an NVIDIA GPU, run commands with `uv run --no-sources ...` instead, which installs the CUDA build of PyTorch.

### Get the data

The notebook downloads the PCam validation and test images (about 0.9 GB each) and all labels and metadata from Zenodo into `data/raw/` on first run. The full training images are 7 GB, so the notebook uses a seeded 20,000-patch training subset in `data/processed/`. To make the subset (this downloads the training images once):

```bash
uv run python -c "
from pcam_robustness.data import download_file, make_train_subset
download_file('train', 'meta')
download_file('train', 'x')
make_train_subset(20000, 42)
"
```

### Train the models

Training uses the full training set and needs a GPU. Train the three seeds of the final model:

```bash
for seed in 42 43 44; do
  uv run --no-sources python scripts/train_cnn.py --run-name plateau_seed_$seed --set seed=$seed
done
```

On a Slurm cluster, submit the same runs with `sbatch scripts/train_cnn.slurm --run-name plateau_seed_42 --set seed=42`. Each run saves its weights to `models/<run>.pt` and its settings and metrics to `results/<run>.yaml`. Settings live in [configs/cnn.yaml](configs/cnn.yaml).

### Robustness tests and the test set

```bash
uv run --no-sources python scripts/robustness.py --models plateau_seed_42 plateau_seed_43 plateau_seed_44
uv run --no-sources python scripts/evaluate_test.py --models plateau_seed_42 plateau_seed_43 plateau_seed_44
```

Each script has a `--quick` option that runs on 256 validation patches in about a minute on a CPU, to check the setup. Severity levels are in [configs/robustness.yaml](configs/robustness.yaml).

### Run the notebook

Open [notebooks/pcam_robustness.ipynb](notebooks/pcam_robustness.ipynb) in VS Code or Jupyter with the project's environment, or run it from the command line:

```bash
uv run jupyter execute --inplace notebooks/pcam_robustness.ipynb
```

It needs the training subset and the three trained models in `models/`. A full run takes about 11 minutes on a CPU.

### Use the exported model

The notebook exports the seed-42 model to `models/plateau_seed_42.onnx`. It takes float patches in [0, 1] with shape (patches, 3, 96, 96) and returns one tumor probability per patch:

```python
import onnxruntime
import torch

from pcam_robustness.export import onnx_probabilities

session = onnxruntime.InferenceSession(
    "models/plateau_seed_42.onnx", providers=["CPUExecutionProvider"]
)
patches = torch.rand(4, 3, 96, 96)  # replace with real patches
probabilities = onnx_probabilities(session, patches)  # checks input and output
is_tumor = probabilities >= 0.441  # threshold for a 5% false-positive rate
```

### Project structure

```
configs/     settings for data, training, and robustness tests
data/        downloaded PCam files and the training subset (not in Git)
models/      trained weights and the ONNX export (not in Git)
notebooks/   the report notebook
results/     run settings, metrics, and job logs
scripts/     training, robustness, and test-set scripts, with Slurm files
src/pcam_robustness/   the Python package used by the notebook and scripts
```

## Known Issues

- **Lower performance on new slides.** Sensitivity at a 5% false-positive rate is 85% on validation but 74% on the test set, which comes from a separate batch of Camelyon16 slides.
- **Fragile to color and blur.** A hue shift of +10 degrees drops validation sensitivity to 48%, and a blur of 1 pixel drops it to 54%.
- **The model does not focus on the labeled center.** Only about 10% of its attribution falls in the center 32x32, slightly below the center's share of the area.
- **Trained weights are not in the repository.** They must be retrained (see above) before the notebook can run Steps 5 to 8.
- **`uv run --no-sources` changes `uv.lock`.** On a GPU machine, restore it with `git checkout -- uv.lock` before pulling updates.
- **Restart the notebook kernel after changing package code**, or the notebook keeps using the old version.
- **Integrated Gradients is slow on a CPU,** about 2 seconds per patch per model.
- **Not for clinical use.** This is a research and learning project.

## Feature Roadmap

- Train with random hue, saturation, blur, and noise augmentation, and compare the new model with this one on the same robustness tests and test set.
- Reduce overfitting further; training ROC-AUC (0.990) is still well above validation (0.965).
- Try stain normalization as an alternative to color augmentation.
- Test on slides from other hospitals, for example the WILDS Camelyon17 dataset.
- Average the predictions of the three seeds into one ensemble.
- Add an automated test (pytest) that the ONNX export matches PyTorch.

## Contributing

Contributions are welcome. Fork the repository, create a branch for your change, and open a pull request. Before opening it, run:

```bash
uv run ruff check src scripts notebooks
uv run ruff format src scripts notebooks
uv run mypy src/pcam_robustness scripts
```

Keep reusable code in the `pcam_robustness` package, give every public function a Google-style docstring, and keep data and models out of Git.

## License

The code is distributed under the MIT License; see [LICENSE](LICENSE). The PCam data is not included and has its own license; see [DATA_CARD.md](DATA_CARD.md).

## Contact

RohanCastillo — rohanskastillo@gmail.com
