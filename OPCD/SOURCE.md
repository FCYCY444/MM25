# OPCD — 来源与导入状态

**当前状态：已导入实际源码快照。**

- 原仓库：https://github.com/qinhongda8/OPCD
- 核查日期：2026-12-03
- 论文编号：MM25-0025
- 研究方向：冠层图、叶面斑块
- 许可：Apache-2.0

## 许可说明

Retain the original license, copyright and NOTICE files; preserve third-party license exceptions. This is a noncommercial research reference archive; all upstream licenses and third-party notices remain applicable.

核查依据：

- https://github.com/qinhongda8/OPCD/tree/9d3573b751e47c8840dc1bd6082080fe4f5c4f65
- https://github.com/qinhongda8/OPCD/blob/9d3573b751e47c8840dc1bd6082080fe4f5c4f65/LICENSE

## 实际快照

- 上游分支：`main`
- 固定提交：`9d3573b751e47c8840dc1bd6082080fe4f5c4f65`
- 导入范围：整个仓库的已跟踪文件。指定子目录时，同时保留根目录文件。
- 已复制上游文件：108；其中代码文件：41。
- 上游源码按字节保留；未运行其安装、训练或其他程序。
- 超过 20 MiB 的文件、Git LFS 指针及对象、子模块和指向项目外部的软链接不在本快照内。
- 逐文件 SHA、实际省略项及统计：[`导入记录`](../import-reports/mm25-results/OPCD.json)。

## 原始输入清单（存档）

以下文字保留上传清单的原貌，其中“待下载”等历史描述不代表当前状态；以本页顶部及导入记录为准。

### 冠层图

MM25-0025

Object-Preserving Counterfactual Diffusion Augmentation for Single-Domain Generalized Object Detection

- 部分增强实现。作者说明当前主要提供获取目标掩膜阶段，生成和随机插入还依赖原训练流程。 [作者仓库](https://github.com/qinhongda8/OPCD)
- 查看 [OCA.py](https://github.com/qinhongda8/OPCD/blob/main/OCA.py)、[object_mask.py](https://github.com/qinhongda8/OPCD/blob/main/object_mask.py)、[OCA_demo_data](https://github.com/qinhongda8/OPCD/tree/main/OCA_demo_data)。[Apache-2.0](https://github.com/qinhongda8/OPCD/blob/main/LICENSE)。

### 叶面斑块

MM25-0025

Object-Preserving Counterfactual Diffusion Augmentation for Single-Domain Generalized Object Detection

- 部分增强实现。作者说明当前主要提供获取目标掩膜阶段，生成和随机插入还依赖原训练流程。 [作者仓库](https://github.com/qinhongda8/OPCD)
- 查看 [OCA.py](https://github.com/qinhongda8/OPCD/blob/main/OCA.py)、[object_mask.py](https://github.com/qinhongda8/OPCD/blob/main/object_mask.py)、[OCA_demo_data](https://github.com/qinhongda8/OPCD/tree/main/OCA_demo_data)。[Apache-2.0](https://github.com/qinhongda8/OPCD/blob/main/LICENSE)。
