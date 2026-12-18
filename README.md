<p align="center">
  <img src="docs/figures/header.svg" width="100%" alt="DSM · Dynamic Semantic Matching · IEEE TIP 2025">
</p>

<h1 align="center">Cross-Domain Few-Shot Medical Image Segmentation<br> via Dynamic Semantic Matching</h1>

<p align="center">
  <a href="https://yazhouzhu19.github.io/"><strong>Yazhou&nbsp;Zhu</strong></a> · Shidong&nbsp;Wang · Tao&nbsp;Zhou · Zechao&nbsp;Li · Haofeng&nbsp;Zhang · Ling&nbsp;Shao<br>
  <em>IEEE Transactions on Image Processing</em> &nbsp;·&nbsp; Vol. 34 &nbsp;·&nbsp; pp. 6669–6682 &nbsp;·&nbsp; 2025
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TIP.2025.3618396"><img src="docs/figures/paper.svg" height="27" alt="IEEE Xplore"></a>
  <a href="https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf"><img src="docs/figures/pdf.svg" height="27" alt="Author PDF"></a>
  <a href="#citation"><img src="docs/figures/cite.svg" height="27" alt="BibTeX citation"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#quick-start">Quick&nbsp;start</a> ·
  <a href="docs/experiments.md">Experiments</a> ·
  <a href="docs/README.zh-CN.md">中文</a>
</p>

**How can a model trained on abdominal CT segment lungs on a chest radiograph?**

Given a few annotated images from the new domain, **Dynamic Semantic Matching
(DSM)** chooses which features to compare with each query image. The number
of channels it keeps can change from one support–query pair to the next.

<p align="center">
  <a href="docs/figures/xray-isic.webp"><img src="docs/figures/xray-isic.webp" width="92%" alt="Lung and skin lesion segmentation. Each row shows the query annotation, labeled support image, SSL-ALP, PATNet and DSM predictions."></a><br>
  <em><a href="https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=9">Figure 6</a> · Transfer from abdominal CT to chest radiographs and dermoscopy.</em>
</p>

## Results

The authors trained DSM on **AMOS-CT** with superpixel pseudo-labels and
evaluated it on four target domains. The table reports Dice similarity coefficients
(**DSC, % ↑**) from [Tables I and II](https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=8).
The two MRI rows use the reported three-structure averages.

| Target domain | 1-shot | 5-shot |
| :--- | ---: | ---: |
| **MS-CMR** · Cardiac MRI | 58.59 ± 4.76 | **59.63 ± 3.87** |
| **MI-PMR** · Pelvic MRI | 51.54 ± 2.39 | **53.82 ± 0.94** |
| **Chest-X-Ray** · Lungs | 78.64 ± 3.05 | **80.24 ± 5.51** |
| **ISIC2018** · Skin lesions | 51.95 ± 3.38 | **53.66 ± 2.27** |

<details>
<summary><strong>See the MRI predictions and per-structure scores</strong></summary>

<p align="center">
  <a href="docs/figures/mri.png"><img src="docs/figures/mri.png" width="100%" alt="Cardiac and pelvic MRI examples comparing SSL-ALP, PATNet and DSM with ground truth and support masks."></a><br>
  <em><a href="https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=9">Figure 5</a> · MS-CMR (left) and MI-PMR (right).</em>
</p>

| Target | Structure | 1-shot DSC (%) | 5-shot DSC (%) |
| :--- | :--- | ---: | ---: |
| MS-CMR | Left ventricular myocardium | 46.83 | 48.43 |
| MS-CMR | Left ventricular blood pool | 65.26 | 65.62 |
| MS-CMR | Right ventricle | 63.67 | 64.83 |
| MI-PMR | Bladder | 59.71 | 62.15 |
| MI-PMR | Central gland | 45.66 | 46.37 |
| MI-PMR | Rectum | 49.25 | 52.94 |

</details>

## Method

A **support** image shows the target structure with an annotation. The model
uses it to predict a mask for a **query** image. DSM adapts the representation
to that particular pair in three steps.

<p align="center">
  <a href="docs/figures/framework.svg"><img src="docs/figures/framework.svg" width="100%" alt="DSM first reweights support and query features, forms mean and median semantic centers, and selects a variable number of channels for query matching."></a><br>
  <em><a href="https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=3">Figure 2</a> · One-shot DSM framework.</em>
  <a href="https://yazhouzhu19.github.io/images/publications/dsm-2025-model-2.svg">Full resolution ↗</a>
</p>

1. **Reweight support and query features (SFR).** Spatial correspondences
   and channel weights emphasize patterns that the two images share.
2. **Describe the foreground from two perspectives.** A masked mean captures
   the overall appearance. A median-ranked foreground feature provides a
   second description that is less sensitive to extreme responses.
3. **Select semantic information dynamically (DSIS).** A selection factor
   $\xi$ determines how many of the $C$ channels to keep. DSM ranks the channels
   and retains the top $k = \lfloor C\xi \rfloor$ for matching.

**How much does adaptive selection help?** On 1-shot cardiac MRI, the paper
reports **58.59%** DSC with dynamic selection, **55.21%** when always retaining
half the channels and **50.55%** with no selection
([Table VI](https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=10)).

## Quick start

Run a full one-way, one-shot forward pass on CPU from the repository root.
The [smoke test](tests/smoke.py) generates a support image, its mask and a
query image. It initializes the model locally and needs no scans or checkpoints.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tests.smoke
```

```text
CPU inference passed. Output shape (1, 2, 64, 64)
```

The two channels give background and foreground probabilities. The test
checks their shape, range and per-pixel sum. The [reference environment](requirements.txt)
uses Python 3.9, PyTorch 2.4 and torchvision 0.19.

> [!NOTE]
> The scores above come from the paper. It describes a frozen ResNet-50
> encoder. The [released model](models/cdfs_dsm.py) uses ResNet-101 and
> combines DSM with regional prototypes. The repository includes no trained
> DSM checkpoint. See the [implementation comparison](docs/experiments.md#paper-and-code)
> before interpreting a new run.

### Work with the code

| Goal | Start here |
| :--- | :--- |
| Inspect feature reweighting and channel selection | [`FewShotSeg.dsm_enhance`](models/cdfs_dsm.py) · [Encoder](models/encoder.py) · [Attention](models/attention.py) |
| Prepare volumes and weights | [Data layout](docs/experiments.md#data-layout) · [Checkpoints](docs/experiments.md#checkpoints) |
| Train on AMOS-CT and evaluate cardiac MRI | [Run a fold](docs/experiments.md#run-a-fold) · [Training script](scripts/train_on_AMOS.sh) · [Evaluation script](scripts/test.sh) |
| Check label mappings, folds and metric definitions | [Dataset definitions](dataloaders/dataset_specifics.py) · [Scoring](utils.py) · [Evaluation protocol](docs/experiments.md#evaluation-protocol) |

## Citation

```bibtex
@article{zhu2025dsm,
  author  = {Zhu, Yazhou and Wang, Shidong and Zhou, Tao and Li, Zechao and Zhang, Haofeng and Shao, Ling},
  title   = {Cross-Domain Few-Shot Medical Image Segmentation via Dynamic Semantic Matching},
  journal = {IEEE Transactions on Image Processing},
  year    = {2025},
  volume  = {34},
  pages   = {6669--6682},
  doi     = {10.1109/TIP.2025.3618396}
}
```

[GitHub citation metadata](CITATION.cff) · [Author homepage](https://yazhouzhu19.github.io/) · [Related work on prototype learning](https://github.com/YazhouZhu19/APP)

The configuration, dataset loader and transformations build on PANet, ADNet
and the augmentation code by Ouyang et al. Figures 2, 5 and 6 are from
[Zhu et al., IEEE TIP 2025](https://doi.org/10.1109/TIP.2025.3618396).
