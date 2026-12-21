# Data Card: PatchCamelyon (PCam)

## Summary

PatchCamelyon (PCam) is a set of 327,680 color image patches, each 96x96 pixels, cut from scanned slides of lymph-node sections stained with hematoxylin and eosin (H&E). Each patch has a binary label: 1 (tumor) if the center 32x32 region contains at least one pixel of metastatic breast cancer tissue, and 0 (normal) otherwise. Tumor in the outer part of a patch does not affect the label. This project uses PCam to train and test a tumor detector and to measure its robustness.

## Source

- **Dataset:** PatchCamelyon, by Bastiaan Veeling and colleagues, available at [github.com/basveeling/pcam](https://github.com/basveeling/pcam).
- **Download:** Zenodo record [2546921](https://zenodo.org/records/2546921), as gzip-compressed HDF5 files (images and labels) and one metadata CSV per split. The project downloads them automatically into `data/raw/`; they are not stored in this repository.
- **Origin:** PCam is built from the Camelyon16 challenge's 400 whole-slide images of sentinel lymph nodes. The slides were scanned with a 40x objective (0.243 microns per pixel), and PCam takes its patches at 10x to widen the field of view.

## License

The PCam README states that the data is provided under the **CC0 license**, following the license of Camelyon16. The Zenodo record lists the MIT License instead; this project follows the CC0 statement in the dataset's own README. This repository's code is under the MIT License and does not redistribute the data.

## Composition

| Split | Patches | Source slides | Tumor share | After removing repeats | Tumor share after |
|---|---|---|---|---|---|
| Train | 262,144 | 216 | 50.0% | 220,027 | 40.5% |
| Validation | 32,768 | 54 | 50.0% | 28,108 | 41.7% |
| Test | 32,768 | 129 | 50.0% | 29,383 | 44.2% |

- **Images:** RGB, 96x96 pixels, 8 bits per channel; the project scales them to [0, 1].
- **Metadata:** for every patch, the source slide name, the patch's position on the slide, whether the patch contains any tumor, and whether its center contains tumor.
- **Splits:** PCam follows Camelyon16's own train/test split. The validation slides are 20% of the Camelyon16 training slides, and no slide appears in more than one split. The test slides come from Camelyon16's separate test set, a different batch from the training and validation slides.

## How the data was made (by the PCam authors)

Background was removed by converting each slide to HSV color, blurring it, and dropping patches whose maximum saturation was below 0.07. Patches were then sampled with a hard-negative mining scheme that used a small CNN to pick normal patches that are hard to classify, while keeping each split close to 50% tumor.

## Processing in this project

- **Repeated patches removed.** Some patches are identical copies taken from the same slide position. The project keeps only the first copy of each (same slide and coordinates), which removes 50,162 patches in total (42,117 train, 4,660 validation, 3,385 test). This changes the tumor share, as shown in the table.
- **Background patches kept.** Nearly blank or background-only patches were inspected and kept, since a deployed model would also see them. Few of them are tumor: of the 101 training-subset patches with a mean saturation of at most 0.02, about 1% are tumor.
- **Training subset for CPU work.** A seeded subset of 20,000 training patches (seed 42), drawn after removing repeats, is saved to `data/processed/` for work on a CPU. All final models were trained on the full 220,027 training patches on a GPU.
- **Tumor outside the center.** Patches with tumor only outside the center 32x32 are labeled normal (673 of them in the raw training split), which follows the dataset's definition.

## Intended Use

Research and teaching on tumor detection in histopathology patches, model robustness, and explainability. The data is not meant for clinical decisions, and a model trained on it is not a medical device.

## Known Limitations

- **Two hospitals only.** Camelyon16 slides come from two Dutch medical centers, so the data covers a small range of scanners and staining. Models trained on it may do worse on slides from elsewhere.
- **Shift between the test set and the other splits.** The test set is a separate batch of slides, and in this project the model found 74% of tumors on test against 85% on validation.
- **Repeated patches.** The original files contain identical copies of some patches. Without removing them, results could be slightly inflated.
- **Patch-level labels from slide annotations.** Labels come from tumor outlines drawn on whole slides, so patches near a tumor's edge can be mislabeled.
- **Not balanced to real-world rates.** Each split is about 50% tumor, far more than in routine practice, where most lymph-node patches are normal.

## Citation

- B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, M. Welling. "Rotation Equivariant CNNs for Digital Pathology." arXiv:1806.03962, 2018.
- B. Ehteshami Bejnordi et al. "Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer." JAMA 318(22):2199–2210, 2017.
