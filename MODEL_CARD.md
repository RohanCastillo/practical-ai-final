# Model Card: PCam Tumor Detector CNN

## Model Details

- **Task:** binary classification of 96x96 lymph-node slide patches: does the center 32x32 region contain metastatic breast cancer tissue?
- **Type:** convolutional neural network (CNN) in PyTorch, `TumorCNN` in [src/pcam_robustness/model.py](src/pcam_robustness/model.py).
- **Architecture:** three blocks with 32, 64, and 128 filters. Each block is two rounds of 3x3 convolution, batch normalization, and ReLU, followed by 2x2 max pooling. Then dropout (0.3) and one linear output. 305,889 weights; each output feature sees a 36x36-pixel region of the input.
- **Input:** RGB patches as floats in [0, 1], shape (patches, 3, 96, 96).
- **Output:** one logit per patch in PyTorch; the exported ONNX file includes the sigmoid and returns a tumor probability.
- **Versions:** three models of the same design, trained with seeds 42, 43, and 44 (`plateau_seed_42/43/44`). The seed-42 model is the one exported to ONNX (`models/plateau_seed_42.onnx`, 1.3 MB).
- **Developer:** RohanCastillo, as a Practical AI final project (2026).

## Intended Use

- **For:** research and learning about tumor detection in histopathology, model robustness, and explainability.
- **Not for:** clinical diagnosis or any decision about a patient. The model has not been validated on data from other hospitals and misses about a quarter of tumors on new slides.

## Training Data

PatchCamelyon (PCam) training split, after removing repeated patches: 220,027 patches from 216 Camelyon16 slides, 40.5% tumor. See [DATA_CARD.md](DATA_CARD.md).

## Training Procedure

- **Loss and optimizer:** binary cross-entropy; Adam with a starting learning rate of 0.0003, halved whenever validation loss has not improved for 2 epochs.
- **Batches and stopping:** batch size 64, at most 20 epochs, early stopping after 5 epochs without a better validation loss, keeping the best epoch's weights (best epochs 8, 10, and 13).
- **Augmentation:** each training patch gets a random one of its 8 orientations (flips and 90-degree rotations). No color, blur, or noise augmentation.
- **Hardware:** one GPU on the Rutgers Amarel cluster.
- **Tuning:** every setting was chosen on validation data, one change at a time: learning rate, then dropout, augmentation, batch normalization, two convolutions per block, and the learning-rate schedule. Each kept change was confirmed over three seeds. Weight decay was tried and not kept.

## Decision Threshold

Each model calls a patch tumor when its probability is at or above a threshold set for a 5% false-positive rate on clean validation patches: 0.441 (seed 42), 0.396 (seed 43), and 0.307 (seed 44). The thresholds are fixed and were not changed for the robustness tests or the test set.

## Evaluation

The main metric is sensitivity (share of tumor patches found) at a 5% false-positive rate, since a missed metastasis matters more than a false alarm. The goals, set before training, were sensitivity of at least 85%, ROC-AUC of at least 0.90, and a spread across seeds of at most 2 points, all on validation.

**Mean ± standard deviation over the three seeds:**

| Split | Patches | ROC-AUC | Sensitivity at 5% false-positive rate |
|---|---|---|---|
| Train | 220,027 | 0.990 ± 0.001 | 96.0% ± 0.7% |
| Validation | 28,108 | 0.965 ± 0.000 | 85.4% ± 1.0% |
| Test | 29,383 | 0.907 ± 0.020 | 74.1% ± 3.0% |

**Test set at the fixed thresholds:**

| Model | ROC-AUC | Sensitivity | False-positive rate | Accuracy | Missed tumors | False positives |
|---|---|---|---|---|---|---|
| Seed 42 (exported) | 0.910 | 72.8% | 4.3% | 85.6% | 3,536 | 702 |
| Seed 43 | 0.924 | 75.8% | 4.4% | 86.8% | 3,149 | 717 |
| Seed 44 | 0.885 | 70.2% | 4.6% | 84.2% | 3,878 | 752 |

The test set has 12,994 tumor and 16,389 normal patches. The model meets all three goals on validation, but on the test set, which comes from a separate batch of slides, sensitivity drops by 11 points and the spread across seeds grows to 3 points. The non-ML baseline (center hematoxylin density) reached a validation ROC-AUC of 0.557 and found 0.6% of tumors at a 5% false-positive rate.

## Robustness

Measured on all validation patches, with the same patches and noise for every model and the threshold kept fixed (sensitivity, mean of three seeds; 85% with no change):

| Change | Sensitivity |
|---|---|
| Hue shift −10° / +10° / +20° | 85% / 48% / 12% |
| Saturation ×0.75 / ×1.5 | 63% / 9% |
| Gaussian blur σ = 1 / 2 pixels | 54% / 39% |
| Gaussian noise at 25 / 20 dB SNR | 73% / 45% |

The model is most fragile to small color changes, then to blur. Under blur, false positives also rise and the three seeds disagree strongly.

## Explainability

Integrated Gradients (Captum, white baseline) on 50 validation patches per model shows attribution on cell nuclei across the whole patch. The labeled center 32x32 receives 10.5% of the attribution in tumor patches and 9.9% in normal patches, slightly below its 11% share of the area, so the model uses the surrounding tissue as much as the center. Its mistakes show faint attribution, mostly near the patch edges.

## Deployment

The ONNX export ([src/pcam_robustness/export.py](src/pcam_robustness/export.py)) accepts any number of patches. Its probabilities match PyTorch within 7e-7 on 256 validation patches. Scoring through `onnx_probabilities` runs guardrails that reject inputs with the wrong shape, integer or unscaled pixels, or missing values, and outputs that are not one probability in [0, 1] per patch.

## Monitoring for Data Drift

New scanners, stains, or slide preparation can shift image colors and sharpness, and the robustness tests show the model loses sensitivity quickly when that happens. In use, the color statistics of incoming patches (mean hue and saturation) and their sharpness should be compared with the validation set, and the share of patches flagged as tumor should be tracked over time. Patches far outside the validation range should be set aside for review rather than scored. If drift persists, the model should be retrained with data from the new source or with color and blur augmentation, and its threshold reset on new validation data.

## Limitations

- Lower sensitivity on slides from a new batch (74% on test against 85% on validation), and fragile to color and blur changes.
- Trained on slides from only two medical centers (Camelyon16), so it may do worse on other scanners and stains.
- Still overfits: training ROC-AUC 0.990 against 0.965 on validation.
- Does not focus on the labeled center, so tumor at the edge of a patch can affect its score.
- Scores single patches; a full slide needs many patches and a way to combine them.

## Ethical Considerations

A missed metastasis can lead to under-treatment, and a false alarm to unnecessary procedures, so any use near patients would need review by a pathologist and validation on local data. The training data is public and de-identified.
