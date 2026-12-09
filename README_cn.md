<div align="center">

# SimpleZ3D

### A Simple Framework for Zero-Shot 3D Industrial Anomaly Detection

**面向零样本三维工业异常检测的简洁框架**

**Pattern Recognition · 第 180 卷 · 文章号 114237 · 2026**

[**Hui Gao**](https://github.com/ghui-coder)<sup>1</sup>, Wenlong Zhao<sup>2</sup>, **Yuzhong Zhong**<sup>1,✉</sup>, Maoning Wang<sup>1</sup>, Jianwei Zhang<sup>2</sup>

<sup>1</sup> 四川大学电气工程学院  
<sup>2</sup> 四川大学计算机学院

[![Paper](https://img.shields.io/badge/Paper-Pattern_Recognition_2026-2563eb?style=flat-square)](https://doi.org/10.1016/j.patcog.2026.114237)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github)](https://github.com/ghui-coder/SimpleZ3D)
[![Setting](https://img.shields.io/badge/Setting-Training--free_Zero--shot-059669?style=flat-square)](#overview)
[![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

**[论文](https://doi.org/10.1016/j.patcog.2026.114237) · [快速运行](#quick-start) · [实验结果](#results) · [引用格式](#citation)**

[English](README.md) | **简体中文**

</div>

本仓库提供 **SimpleZ3D** 的官方实现。该方法仅利用无标签测试数据完成异常检测与定位，无需训练或微调，并通过统一的评分流程支持 **RGB-深度多模态检测**和 **RGB 单模态检测**。

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="SimpleZ3D 总体框架：特征提取、双路径近邻评分与分数聚合">
</p>

## 📖 目录

- [研究动机与方法](#overview)
- [主要实验结果](#results)
- [异常定位可视化](#visualization)
- [环境配置](#installation)
- [预训练模型](#pretrained-models)
- [数据集准备](#datasets)
- [快速运行](#quick-start)
- [参数与输出](#configuration)
- [常见问题](#faq)
- [引用格式](#citation)
- [致谢与使用许可](#acknowledgements)

<a name="overview"></a>
## 🔎 研究动机与方法

将仅依赖测试数据的零样本异常检测扩展到三维工业场景，需要解决三个问题：三维预训练数据不足、不同模态的特征表示存在差异，以及物体姿态变化导致的局部特征不一致。SimpleZ3D 采用共享图像骨干与测试时参考图像检索，在简洁流程中结合外观信息和几何信息。

<p align="center">
  <img src="assets/motivation.png" width="100%" alt="研究动机：三维预训练不足、模态表示差异和姿态变化引起的特征不一致">
</p>

- **无需训练与文本提示。** 不使用正常训练集、辅助异常标注或文本提示，也不微调预训练模型。
- **RGB 与深度共享特征空间。** 使用同一个预训练 DINOv2 骨干分别提取 RGB 图像和深度表示的特征，实现隐式跨模态对齐。
- **双路径近邻特征评分机制 DNNFSM。** 分别利用平均池化和最大池化描述子检索参考图像，从两个互补视角计算 patch 异常分数。
- **统一支持二维检测。** 对同一张 RGB 图像，利用 DINOv2 与 CLIP 的表示差异构造互补特征，模拟多模态信息。

具体流程包括：提取多层、多尺度邻域特征；按余弦相似度选择参考图像；计算查询 patch 与各参考图像之间的最近邻欧氏距离，并对参考图像求平均。两条参考路径的分数相乘，两种模态或骨干的分数相加，再对层与尺度求平均。最终异常图经过插值恢复分辨率，图像级异常分数取异常图最大值。

**评测设定：** 每个类别的无标签测试图像共同构成参考池，查询图像不会检索自身作为参考。这是利用测试集信息的传导式推理设定，评测时需要同类的其他测试图像。

<a name="results"></a>
## 🏆 主要实验结果

以下为**论文报告结果**，并非本文档运行代码后新生成的结果。指标单位均为百分数，数值越高越好。

### RGB-深度多模态异常检测

| 数据集 | 设定 | I-AUROC | P-AUROC | AUPRO@30% | AUPRO@1% |
|:--|:--:|--:|--:|--:|--:|
| MVTec 3D-AD | 0-shot | **92.6** | **99.7** | **98.8** | **72.3** |
| Eyecandies | 0-shot | **90.3** | **98.4** | **93.2** | **62.5** |

<details>
<summary><b>展开：MVTec 3D-AD 零样本、少样本与全样本方法完整比较</b></summary>

<p><img src="assets/mvtec3d.png" width="100%" alt="论文表 2：MVTec 3D-AD 数据集上的完整结果比较"></p>

</details>

<details>
<summary><b>展开：Eyecandies 完整比较</b></summary>

<p><img src="assets/eyecandies.png" width="100%" alt="论文表 3：Eyecandies 数据集上的完整结果比较"></p>

</details>

### RGB 单模态异常检测

| 数据集 | I-AUROC | I-F1-max | I-AP | P-AUROC | P-F1-max | P-AP | AUPRO | mAD |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| MVTec AD | 97.4 | 96.8 | 98.7 | 96.9 | 63.2 | 62.9 | 95.3 | 87.3 |
| VisA | 93.2 | 89.8 | 93.1 | 98.9 | 51.9 | 48.2 | 94.2 | 81.4 |
| BTAD | 95.8 | 94.3 | 97.9 | 98.2 | 64.7 | 65.4 | 87.3 | 86.2 |

<details>
<summary><b>展开：三个二维数据集与零样本、少样本方法的比较</b></summary>

<p><img src="assets/2D_dataset.png" width="100%" alt="论文表 4：MVTec AD、VisA 和 BTAD 上的零样本与少样本方法比较"></p>

</details>

<details>
<summary><b>展开：与无监督方法的补充比较</b></summary>

<p><img src="assets/2D_dataset2.png" width="100%" alt="论文表 5 至表 7：三个二维数据集上与无监督方法的比较"></p>

</details>

当前评测入口返回图像级和像素级 AUROC、F1-max、AP，以及默认 FPR 截断为 0.3 的 AUPRO。**AUPRO@1% 和 mAD 属于论文报告指标，当前入口不会单独导出这两项。** 上表保留论文中的原始数值。

<a name="visualization"></a>
## 🎨 异常定位可视化

### MVTec 3D-AD

<p align="center"><img src="assets/mvtec3d_vis.png" width="100%" alt="MVTec 3D-AD 异常定位结果比较"></p>

### Eyecandies

<p align="center"><img src="assets/eyecandies_vis.png" width="100%" alt="Eyecandies 异常定位结果比较"></p>

### MVTec AD、VisA 和 BTAD

<p align="center"><img src="assets/2d_vis.png" width="100%" alt="三个二维工业数据集上的异常定位结果比较"></p>

<a name="installation"></a>
## 🛠️ 环境配置

下载代码，后续命令均在工程根目录执行：

```bash
git clone https://github.com/ghui-coder/SimpleZ3D.git
cd SimpleZ3D
```

下面提供默认 DINOv2/CLIP 配置的安装示例，并非附件中提供的环境锁定文件。当前发布入口按使用 CUDA 的 NVIDIA GPU 编写。

```bash
conda create -n simplez3d python=3.10 -y
conda activate simplez3d

pip install torch==2.0.1 torchvision==0.15.2 \
  --index-url https://download.pytorch.org/whl/cu118

pip install "numpy<2" -r requirements.txt \
  pyyaml pillow scipy pandas tifffile regex
```

补充安装项用于 YAML 配置、图像与深度文件读取，以及 VisA 元数据生成。请根据驱动选择适配的 PyTorch 版本，参考 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)。代码还包含 DINOv3 加载分支；论文默认配置使用 DINOv2。

<a name="pretrained-models"></a>
## 📦 预训练模型

本方法无需训练任务专用权重，但仍需准备特征提取骨干的预训练参数。

| 模式 | 默认骨干 | 当前代码的加载方式 |
|:--|:--|:--|
| RGB 单模态 | DINOv2 ViT-L/14 + CLIP ViT-L/14@336 | DINOv2 使用 Torch Hub；CLIP 加载 OpenAI 预训练参数 |
| RGB-深度多模态 | 参数共享的 DINOv2 ViT-L/14 | 使用本地 DINOv2 仓库与本地预训练权重 |

多模态检测所需权重可从 [DINOv2 官方仓库](https://github.com/facebookresearch/dinov2#pretrained-models)获取。在 [`models/simplez3d_mm.py`](models/simplez3d_mm.py) 的 `load_backbone()` 中修改：

1. `torch.hub.load(...)` 中的本地仓库路径：指向本工程包含 `hubconf.py` 的 `dinov2/` 目录。
2. 对应骨干的 `local_ckpt`：指向下载好的权重，例如 `checkpoints/dinov2_vitl14_pretrain.pth`。

附件代码中这些位置仍是作者机器的绝对路径，换机器运行时需要更新。CLIP 使用工程自带的 OpenCLIP 实现，首次运行可能下载预训练权重。

<a name="datasets"></a>
## 🗂️ 数据集准备

从原始提供方下载数据，并通过 `--data_path` 指定对应根目录。仓库不包含数据集文件和模型权重。

| 数据集 | 标识符 | 类别数 | 输入 | 入口 | 数据来源 |
|:--|:--|--:|:--|:--|:--|
| MVTec AD | `mvtec_ad` | 15 | RGB | `simplez3d_2d_main.py` | [MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad) |
| VisA | `visa` | 12 | RGB | `simplez3d_2d_main.py` | [VisA](https://github.com/amazon-science/spot-diff) |
| BTAD | `btad` | 3 | RGB | `simplez3d_2d_main.py` | [VT-ADL](https://github.com/pankajmishra000/VT-ADL) |
| MVTec 3D-AD | `mvtec3d` | 10 | RGB + XYZ 提取的深度 | `simplez3d_mm_main.py` | [MVTec](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad) |
| Eyecandies | `eyecandies` | 10 | RGB + 深度 | `simplez3d_mm_main.py` | [Eyecandies](https://eyecan-ai.github.io/eyecandies/) |

### MVTec AD 与 BTAD

根目录应直接包含类别文件夹。MVTec AD 包含 `bottle`、`cable` 等类别；BTAD 包含 `01`、`02` 和 `03`。

| 相对路径 | 内容 |
|:--|:--|
| `<category>/test/good/` | 正常测试图像；BTAD 使用 `ok` |
| `<category>/test/<defect>/` | 异常测试图像 |
| `<category>/ground_truth/<defect>/` | 对应异常掩码 |

### VisA

保留原始 `split_csv/1cls.csv`、类别目录和图像/掩码路径。加载器读取 `<visa_root>/meta.json`。使用附件中的工具生成该文件：

```bash
python -c "from datasets.visa_preprocess import VisASolver; VisASolver(root='/path/to/visa').run()"
```

### MVTec 3D-AD

| 相对路径 | 内容 |
|:--|:--|
| `<category>/test/<state>/rgb/` | RGB 图像 |
| `<category>/test/<state>/xyz/` | TIFF 格式的有组织 XYZ 点云 |
| `<category>/test/<defect>/gt/` | 缺陷掩码 |

正常状态名称为 `good`。加载器从 XYZ 点云的 Z 坐标提取深度。

### Eyecandies

当前加载器使用下面的**整理后目录结构**。如果下载的数据采用其他划分或文件组织方式，需要先准备为此结构。

| 相对路径 | 内容 |
|:--|:--|
| `CandyCane/test/good/rgb/` | 正常 RGB 图像 |
| `CandyCane/test/good/depth/` | 正常 PNG 深度图 |
| `CandyCane/test/<defect>/rgb/` | 异常 RGB 图像 |
| `CandyCane/test/<defect>/depth/` | 异常 PNG 深度图 |
| `CandyCane/test/<defect>/gt/` | 对应掩码 |

其他类别按相同结构放置。加载器将 `000_depth.png` 对应到 RGB 图像 `000.png` 和掩码 `000.png`。根目录下应直接出现 `CandyCane`、`ChocolateCookie` 等类别，避免额外嵌套一层目录。缺失异常掩码时，不能将该样本作为有效定位标注进行评测。

<a name="quick-start"></a>
## 🚀 快速运行

多模态检测前，先按上文更新本地 DINOv2 路径。将 `/path/to/...` 替换为实际数据目录。下面的命令均显式指定 `--config`，避免依赖入口文件里保存的作者机器路径。

### MVTec 3D-AD

```bash
python examples/simplez3d_mm_main.py \
  --config configs/simplez3d_mm.yaml \
  --dataset_name mvtec3d \
  --data_path /path/to/mvtec_3d_anomaly_detection \
  --class_name ALL --device 0 --save_excel true
```

### Eyecandies

```bash
python examples/simplez3d_mm_main.py \
  --config configs/simplez3d_mm.yaml \
  --dataset_name eyecandies \
  --data_path /path/to/eyecandies \
  --class_name ALL --device 0 --save_excel true
```

### MVTec AD

```bash
python examples/simplez3d_2d_main.py \
  --config configs/simplez3d_2d.yaml \
  --dataset_name mvtec_ad \
  --data_path /path/to/mvtec_anomaly_detection \
  --class_name ALL --device 0 --save_excel true
```

### VisA

```bash
python examples/simplez3d_2d_main.py \
  --config configs/simplez3d_2d.yaml \
  --dataset_name visa \
  --data_path /path/to/visa \
  --class_name ALL --device 0 --save_excel true
```

### BTAD

```bash
python examples/simplez3d_2d_main.py \
  --config configs/simplez3d_2d.yaml \
  --dataset_name btad \
  --data_path /path/to/btad \
  --class_name ALL --device 0 --save_excel true
```

只测一个类别时，将 `ALL` 替换为对应名称，例如 `bottle`、`carrot`、`CandyCane` 或 `01`。使用 PyCharm 时，将工作目录设为工程根目录，并填写相同的运行参数。

<a name="configuration"></a>
## ⚙️ 参数与输出

### 附件 YAML 中的实际默认值

| 参数 | RGB 单模态 | RGB-深度多模态 |
|:--|:--|:--|
| 配置文件 | `configs/simplez3d_2d.yaml` | `configs/simplez3d_mm.yaml` |
| 默认数据集 | `visa` | `mvtec3d` |
| 输入分辨率 | `518` | `518` |
| 特征提取 batch size | `1` | `1` |
| 配置中保存的特征层索引，从 0 开始 | `[5, 11, 17, 23]` | `[11, 14, 17, 23]` |
| 对应论文层号，从 1 开始 | `[6, 12, 18, 24]` | `[12, 15, 18, 24]` |
| 聚合尺度 `r_list` | `[1, 3, 5]` | `[1, 3]` |
| 参考比例 `DNNFSM.alpha` | `0.2` | `0.05` |
| 子集数量 `divide_num` | `2` | `1` |
| 保存 Excel / 可视化 | `False` / `False` | `False` / `False` |

命令行参数覆盖对应的 YAML 字段。二维分支的两个骨干由 YAML 中的 `backbone_name1`、`backbone_name2` 设置，`DNNFSM.alpha` 也在 YAML 中修改；二维模型不会读取通用的 `backbone_name` 字段。

| 常用参数 | 作用 |
|:--|:--|
| `--dataset_name`、`--data_path` | 数据集标识与根目录 |
| `--class_name` | 类别名称或 `ALL` |
| `--device` | CUDA 设备编号 |
| `--img_resize`、`--batch_size` | 输入分辨率与提取批大小 |
| `--feature_layers`、`--r_list` | 特征层与邻域聚合尺度 |
| `--divide_num` | 测试子集数量 |
| `--output_dir` | 输出根目录 |
| `--save_excel true` | 保存逐类别和平均指标 |
| `--vis true` | 保存异常热力图 |
| `--vis_type whole_norm` | 全部图像共享归一化；`single_norm` 为逐图归一化 |

`divide_num > 1` 会缩小每个子集使用的参考池，改变测试时参考设定，因而可能影响结果。比较实验时需要记录这一参数；附件二维 YAML 当前设置为两个子集。

### 结果保存位置

入口程序创建以下结果目录：

```text
<output_dir>/<dataset_name>/<backbone_name>/imagesize<img_resize>/
```

二维分支的目录使用 `backbone_name1`。启用保存后，`results.xlsx` 包含逐类别指标与平均值；启用 `--vis true` 后，热力图按类别和缺陷类型保存在子目录中。终端和 Excel 使用百分数，内部指标函数返回 0-1 范围的数值。

<a name="faq"></a>
## 💬 常见问题

**找不到配置文件或本地预训练权重。**  
从工程根目录运行，并显式传入 `--config configs/simplez3d_2d.yaml` 或 `--config configs/simplez3d_mm.yaml`。多模态分支还需要更新骨干加载器中的本地路径。

**Eyecandies 提示不存在 `CandyCane/test`。**  
检查 `--data_path` 是否直接包含类别文件夹，并核对测试数据结构。若原始下载文件采用其他组织方式，仅修改根目录还不够。

**在 `computing metrics...` 停止，或返回 `-9`。**  
查看系统内存和操作系统日志。全分辨率像素指标会分配 CPU 工作数组，同时图像特征可能仍保存在缓存中；提取时 batch size 较小不等于整个类别的缓存较小。`-9` 表示强制终止，具体原因需要系统日志确认。调整分辨率、参考子集或评测设置时，应记录相应参数。

**能否只输入一张图像作为整个参考池？**  
方法需要其他同类测试图像作为参考。当前评分代码使用 `K = int(alpha * N)`，每个评测子集需要满足 `K >= 1`，并能排除查询图像自身。

**为什么有些输出名称仍然包含 MuSc？**  
部分日志和工作表名称沿用了基础实现中的字符串。实际执行流程由所选入口与评分代码决定。

<a name="citation"></a>
## 📚 引用格式

如果本工作对你的研究有帮助，请引用：

```bibtex
@article{gao2026simplez3d,
  title   = {SimpleZ3D: A simple framework for zero-shot 3D industrial anomaly detection},
  author  = {Gao, Hui and Zhao, Wenlong and Zhong, Yuzhong and Wang, Maoning and Zhang, Jianwei},
  journal = {Pattern Recognition},
  volume  = {180},
  pages   = {114237},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.114237},
  url     = {https://doi.org/10.1016/j.patcog.2026.114237}
}
```

<a name="acknowledgements"></a>
## 🤝 致谢与使用许可

本实现基于 [MuSc](https://github.com/xrli-U/MuSc)、[DINOv2](https://github.com/facebookresearch/dinov2)、[OpenCLIP](https://github.com/mlfoundations/open_clip) 和 [PatchCore](https://github.com/amazon-science/patchcore-inspection) 的开源代码构建。VisA 元数据工具改编自 [VAND-APRIL-GAN](https://github.com/ByChelsea/VAND-APRIL-GAN)。感谢相关作者开放代码与模型。

仓库中的 MIT 许可声明见 [LICENSE](LICENSE)，原上游版权声明予以保留。工程包含的第三方组件与预训练权重分别遵循各自的许可与使用条款。

如有问题，欢迎提交 [Issue](https://github.com/ghui-coder/SimpleZ3D/issues)，或联系 [Hui Gao](mailto:gaohui@stu.scu.edu.cn)。
