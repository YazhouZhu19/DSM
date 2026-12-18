# Running the released DSM model

[Overview](../README.md) · [Results](../README.md#results) · [中文说明](README.zh-CN.md) · [Author manuscript](https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf)

The included example trains a model on AMOS-CT and scores one cardiac MRI
fold. Use it to study the public implementation. The paper reports a wider
experiment across four target domains.

## Paper and code

| Detail | [Paper, §IV](https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=7) | Public implementation |
| :--- | :--- | :--- |
| Backbone | Frozen MS-COCO ResNet-50 | [ResNet-101](../models/encoder.py), included in the SGD optimizer |
| Hidden features | Outputs from encoder stages 2, 3 and 4 | [`dsm_enhance`](../models/cdfs_dsm.py) uses a half-resolution map and two copies of the full-resolution map from a single feature level |
| Matching | Selected semantic center and a mask decoder | A learned gate blends the DSM center with regional prototypes refined by three BATE iterations |
| Normalization | Slice intensities scaled to [0, 1] | Volume-wise standardization by mean and standard deviation |
| Training | PyTorch 1.10.2, batch of 4, 40,000 steps | [Example launcher](../scripts/train_on_AMOS.sh) uses PyTorch 2.4, batch of 1, 40,000 steps |
| Evaluation | 1-shot and 5-shot | [`test.py`](../test.py) passes one support slice per query slice |

The example uses the paper's training length, pseudo-label supervision and
learning-rate schedule. The original shell script specified ground-truth
supervision and 200,000 steps with a dataset key absent from the loader.
The [original snapshot](https://github.com/YazhouZhu19/DSM/tree/098197c204c05b461c7b150a0a777d5dee036e53)
is available for comparison.

The model randomly divides channels between the two semantic centers even
in evaluation mode. The public DSIS path converts the selection factor to
a Python scalar with `xi.item()` and uses indices from `topk`. The hard
selection step does not propagate gradients through the count or ranking.
Record the revision, seed and checkpoint when comparing variants.

## Data layout

Use prepared 256 × 256 slices in NIfTI volumes. Data acquisition, raw scan
conversion, supervoxel generation and the original case manifest are external
to this repository. Run commands from the repository root.

```text
data/
├── AMOS/amos_ct/
│   ├── amos_ct_normalized/
│   │   ├── image_<id>.nii.gz
│   │   └── label_<id>.nii.gz
│   └── supervoxels_5000/
│       └── supervoxel_<id>.nii.gz
└── Cardiac/
    ├── bSSFP/cmr_bssFP_normalized/
    │   ├── image_<id>.nii.gz
    │   └── label_<id>.nii.gz
    └── LGE/cmr_LGE_normalized/
        ├── image_<id>.nii.gz
        └── label_<id>.nii.gz
```

- **CT training.** The [loader](../dataloaders/datasets.py) reads all three
  CT file types, including anatomical labels when using supervoxel targets.
  Match numeric IDs and voxel grids across them. The lists are sorted
  independently by ID and paired by position. Training preloads the selected
  volumes into RAM.
- **Sampling.** Use nonconstant images and integer masks with zero background.
  The sampler requires a foreground region spanning adjacent slices, with at
  least 200 pixels on one slice of the pair. Cases without eligible regions
  can stall sampling.
- **Cardiac MRI.** Prepare the sequence you intend to evaluate. The loader
  recognizes myocardium (1 or 200), left ventricular blood pool (2 or 500)
  and right ventricle (3 or 600). Supply masks at 256 × 256 to avoid resampling
  discrete labels with linear interpolation.
- **Other targets.** The [chest radiograph](../dataloaders/dataset_chest_x_ray.py)
  and [ISIC](../dataloaders/dataset_isic.py) loaders use separate interfaces.
  The volume evaluator does not call them. The prostate dataset keys in
  [`config.py`](../config.py) alone do not establish the paper's MI-PMR split.

## Checkpoints

For training, place the torchvision [DeepLabV3 ResNet-101 COCO weights](https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth)
at `checkpoints/deeplabv3_resnet101_coco-586e9e4e.pth`. After installing the
[dependencies](../requirements.txt), you can download the file with a hash
prefix check using

```bash
python - <<'PY'
from torch.hub import load_state_dict_from_url

load_state_dict_from_url(
    "https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth",
    model_dir="checkpoints", map_location="cpu", check_hash=True, weights_only=True,
)
PY
```

These weights initialize the encoder. Evaluation needs a complete
`FewShotSeg` state dictionary saved by [`train.py`](../train.py). Trained
DSM weights are not bundled.

## Run a fold

Check the [CPU example](../README.md#quick-start) first. To inspect the
dataset paths and configuration defaults without reading volumes or weights,
use Sacred's configuration command.

```bash
python train.py print_config with dataset=AMOS_CT eval_fold=0
python test.py print_config with mode=test dataset=CARDIAC_bssFP eval_fold=0
```

The launchers set task-specific overrides. The first command below trains
on CT for 40,000 updates with SGD, an initial learning rate of 0.001 and a
decay factor of 0.8 every 1,000 updates. The second evaluates the last
snapshot from run 1 on bSSFP MRI. Adjust the run ID and step to match your
chosen snapshot.

```bash
bash scripts/train_on_AMOS.sh 0
bash scripts/test.sh CARDIAC_bssFP 0 exps_train_on_AMOS_CT/CDFS_train_AMOS_CT_cv0/1/snapshots/40000.pth
```

Use `CARDIAC_LGE` for LGE scans. The optional fourth argument specifies the
list of label IDs, for example `'[1,2,3]'`. For a different volume dataset,
provide its configured key and an explicit label list. Set `NUM_WORKERS`
to change data loading parallelism or `CUDA_VISIBLE_DEVICES` to select a GPU.
The default worker count is zero. Full-resolution attention is memory
intensive. CPU is intended for small checks.

## Evaluation protocol

1. The [fold definitions](../dataloaders/dataset_specifics.py) use zero-based
   positions in the numerically sorted file list. CT training excludes its
   fold. Cardiac MRI evaluation keeps the selected fold. Adjacent folds
   share boundary cases.
2. For a complete eight-case cardiac fold, the launcher selects the third
   case as support and scores the other seven. For each structure it samples
   three support slices and splits the query's positive slices into three
   consecutive groups. Each group uses its corresponding support slice.
3. The [evaluator](../test.py) uses ground-truth annotations to retain only
   query slices containing the structure. Dice and IoU are averaged across
   query cases for each class. The final Dice averages the class means.

| Output | Contents |
| :--- | :--- |
| `exps_train_on_AMOS_CT/CDFS_train_AMOS_CT_cv<fold>/<run>/snapshots/` | State dictionaries saved every 5,000 updates |
| `results/CDFS_test_<dataset>_cv<fold>/<run>/` | Sacred configuration, metrics log and masks in `interm_preds/` |
| `results.txt` | Most recent single-fold mean Dice as a fraction. Multiply by 100 for percent. |

Saved masks contain the filtered slices without their original physical
geometry. Preserve the logs for each run because `results.txt` is overwritten.

## What has been checked

CPU checks used generated inputs. They covered full 64 × 64 inference, a
synthetic forward and backward pass with an SGD step, and separate loading
of synthetic AMOS-CT and cardiac volumes at 256 × 256. The full medical
datasets, pretrained encoder file, CUDA training and paper benchmarks
have not been verified in these checks.
