<p align="center">
  <img src="figures/header.svg" width="100%" alt="DSM · 动态语义匹配 · IEEE TIP 2025">
</p>

<h1 align="center">基于动态语义匹配的跨域少样本医学图像分割</h1>

<p align="center">
  <a href="https://yazhouzhu19.github.io/"><strong>Yazhou&nbsp;Zhu</strong></a> · Shidong&nbsp;Wang · Tao&nbsp;Zhou · Zechao&nbsp;Li · Haofeng&nbsp;Zhang · Ling&nbsp;Shao<br>
  <em>IEEE Transactions on Image Processing</em> · 2025 年，第 34 卷，6669–6682 页
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TIP.2025.3618396"><img src="figures/paper.svg" height="27" alt="IEEE 论文"></a>
  <a href="https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf"><img src="figures/pdf.svg" height="27" alt="作者手稿"></a>
  <a href="../README.md#citation"><img src="figures/cite.svg" height="27" alt="BibTeX 引用"></a>
</p>

<p align="center">
  <a href="../README.md">English</a> · <a href="experiments.md#data-layout">数据准备</a> · <a href="experiments.md#checkpoints">权重说明</a> · <a href="experiments.md#run-a-fold">训练与评测</a>
</p>

**在腹部 CT 上训练的模型，如何借助少量标注分割胸片中的肺？**

当成像模态和目标器官同时改变时，原本有用的局部纹理可能不再可靠。动态语义匹配（DSM）把带标注的支持图像与待分割的查询图像放在一起分析，根据这一对图像的特征，决定保留哪些通道以及保留多少个通道。

<p align="center">
  <a href="figures/xray-isic.webp"><img src="figures/xray-isic.webp" width="92%" alt="胸片肺野与皮肤镜病灶分割结果。从左至右依次为真实标注、支持样本、SSL-ALP、PATNet 和 DSM。"></a><br>
  <em>图 6 · 从腹部 CT 迁移到胸片和皮肤镜图像。</em>
</p>

## 论文结果

论文以 AMOS-CT 为源域，使用超像素伪标签训练。以下数值来自[手稿表 I、II](https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=8)，指标为 Dice 相似系数（DSC，单位为 %）。两个 MRI 数据集均采用三类结构的平均分。

| 目标域 | 1-shot | 5-shot |
| :--- | ---: | ---: |
| **MS-CMR** · 心脏 MRI | 58.59 ± 4.76 | **59.63 ± 3.87** |
| **MI-PMR** · 盆腔 MRI | 51.54 ± 2.39 | **53.82 ± 0.94** |
| **Chest-X-Ray** · 肺野 | 78.64 ± 3.05 | **80.24 ± 5.51** |
| **ISIC2018** · 皮肤病灶 | 51.95 ± 3.38 | **53.66 ± 2.27** |

<details>
<summary><strong>查看心脏与盆腔 MRI 的分割对比图</strong></summary>

![图 5 · 左侧为 MS-CMR，右侧为 MI-PMR。](figures/mri.png)

</details>

## 方法

<p align="center">
  <a href="figures/framework.svg"><img src="figures/framework.svg" width="100%" alt="DSM 的支持与查询特征重加权、语义中心计算、动态通道选择和掩码预测过程。"></a><br>
  <em>图 2 · 单样本场景下的 DSM 框架。</em> <a href="https://yazhouzhu19.github.io/images/publications/dsm-2025-model-2.svg">高清图 ↗</a>
</p>

1. **支持与查询特征重加权（SFR）**。根据两幅图像的空间对应关系和通道权重，强化共同的语义特征。
2. **从两个角度描述前景**。掩码内的均值概括整体外观，按特征响应排序后位于中间位置的像素提供另一种描述，减轻极端值的影响。
3. **动态语义信息选择（DSIS）**。模型先估计保留通道的比例，再根据重要性选取排名靠前的通道，用于查询图像的分割。

[表 VI](https://yazhouzhu19.github.io/data/papers/dsm-2025.pdf#page=10) 展示了通道选择的作用。在 MS-CMR 的 1-shot 实验中，保留全部通道、固定保留一半通道和动态选择通道的 DSC 分别为 **50.55%、55.21% 和 58.59%**。

## 快速验证

在仓库根目录运行以下命令。示例使用随机初始化的模型和合成图像，无需下载医学数据或预训练权重。验证环境为 Python 3.9 和 PyTorch 2.4。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tests.smoke
```

成功时输出 `CPU inference passed. Output shape (1, 2, 64, 64)`。两个通道分别代表背景和前景。[测试代码](../tests/smoke.py)会检查输出尺寸、概率范围和逐像素概率和。

> [!NOTE]
> 论文使用冻结的 ResNet-50。公开代码使用参与训练的 ResNet-101，并将 DSM 语义中心与区域原型融合。仓库未附训练完成的 DSM 权重。上表数值来自论文，本地测试只验证代码流程。详见[论文与代码的差异](experiments.md#paper-and-code)。

## 训练与评测

参照[数据目录](experiments.md#data-layout)和[权重说明](experiments.md#checkpoints)准备文件。以下示例在 AMOS-CT 上训练第 0 折，再用首次运行保存的第 40,000 步权重评测心脏 bSSFP MRI。请按实际运行编号选择快照。

```bash
bash scripts/train_on_AMOS.sh 0
bash scripts/test.sh CARDIAC_bssFP 0 exps_train_on_AMOS_CT/CDFS_train_AMOS_CT_cv0/1/snapshots/40000.pth
```

评测脚本通过真实标注定位包含目标的查询切片，每次前向计算只使用一张支持切片。导出的掩码只包含筛选后的切片。脚本记录单折平均 Dice，数值乘以 100 后对应百分制。完整说明见[评测协议](experiments.md#evaluation-protocol)。

[引用论文](../README.md#citation) · [作者主页](https://yazhouzhu19.github.io/) · [英文首页](../README.md)
