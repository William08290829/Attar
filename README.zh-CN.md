<div align="center">

<img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/logo.png" alt="Attar: GPU-accelerated VLSI physical design in PyTorch" width="640">

将多样的 P&R 基准测试浓缩成一个即插即用、运行在 GPU 上的 PyTorch 环境。<br>
以分钟而非数天的时间，演进 VLSI 布局、时序优化与布线算法。

[![Python](https://img.shields.io/badge/python-3.8%2B-d9622b?style=flat-square)](https://github.com/RayChang987/Attar/blob/main/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-d99a1e?style=flat-square)](https://pytorch.org)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/attar?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/attar)
[![Validated](https://img.shields.io/badge/validated%20against-OpenROAD-8f6a3f?style=flat-square)](https://github.com/RayChang987/Attar/blob/main/docs/features.md#evaluators)
[![Tests](https://img.shields.io/badge/tests-333%20passing-5f7f1e?style=flat-square)](https://github.com/RayChang987/Attar/tree/main/tests)
[![License](https://img.shields.io/badge/license-MIT-a8946f?style=flat-square)](https://github.com/RayChang987/Attar/blob/main/LICENSE)

[English](README.md) &nbsp;·&nbsp; [繁體中文](README.zh-TW.md) &nbsp;·&nbsp; **简体中文**

[快速开始](#快速开始) &nbsp;·&nbsp; [为什么选 Attar](#为什么选-attar) &nbsp;·&nbsp; [内容总览](#内容总览) &nbsp;·&nbsp;
[运行方式](#运行方式) &nbsp;·&nbsp; [图库](#图库) &nbsp;·&nbsp; [一页总览](https://github.com/RayChang987/Attar/blob/main/docs/overview.md)

</div>

## 快速开始

```bash
pip install attar
```

```python
import attar
d = attar.load('after_fp/orfs_asap7/aes', device='cuda')   # 从 zoo 载入，以张量形式放在 GPU 上
d.place()                                                   # 或用你自己的算法设置 d.pos
print(attar.Evaluator(d).hpwl(), d.timing().wns)            # HPWL，以及与 OpenSTA 一致的 WNS
d.export('aes.def')                                         # 导出回 OpenROAD、Innovus、ICC2 等
```

设计会在首次使用时从 [Attar zoo](https://huggingface.co/datasets/RayChang987/attar-zoo) 下载。GPU 上第一次运行时序分析会编译 kernel（约两分钟，每台机器一次；Colab 则是每个 runtime 一次，除非 `TRITON_CACHE_DIR` 与 `TORCHINDUCTOR_CACHE_DIR` 指向会保留的文件夹）。没有 GPU？所有功能也都能在 CPU 上运行，或在 Colab 试用以下示例：

| notebook | 内容 |
| --- | --- |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/timing_driven_colab.ipynb) | 十五行的时序驱动布局：即下方演示 |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/latte_on_attar.ipynb) | **[DAC 2026] LATTE**：时序驱动 detailed placement，逐步拆解并对照论文主张（英文） |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/p11_attar_superblue18.ipynb) | **[DAC 2026] P11 + [DATE 2025] DATE25**：时序驱动 global placement，一次运行对照两篇论文的主张（英文） |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/sroa_on_attar.ipynb) | **[ICCAD 2025] SROA**：用 GPU 换质量的 detailed placement，逐步拆解并对照论文主张（英文） |

<div align="center">
<img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/demo_placement.gif" alt="以十五行 Python 写成的时序驱动布局，在 cva6 与 swerv 上运行：先为线长布局、做时序分析、按 slack 为 net 加权（如 OpenROAD 的全局布局）、再布局一次、再做时序分析" width="920">

<sub>15 行代码完成时序驱动布局（<a href="examples/timing_driven.py">examples/timing_driven.py</a>）：
cva6 的 WNS 由 -195 ps 改善至 -75 ps，仅需 2.2 秒。</sub>
</div>

## 为什么选 Attar

无论是你的代码或 AI agent 提出的点子，都能在数秒内验证，不必等一整夜的 P&R；而且数字可信：每项指标都在同一份布局上，和它所替代的工具比对过。

<p align="center"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/attar_vs_tools.png" alt="四张卡片，深色为精度、橙色为速度。全局布线：线长误差 0.9%，比 OpenROAD 快 7-22 倍。布局寄生时序：最大 WNS 误差 0.33%，在布局循环中快 21-54 倍。全局布线上的时序：在 OpenROAD 的布线上完全一致，在布线循环中快 6.5-16 倍。功耗：最大误差 0.06%，在布局循环中快 1.4-2.8 倍" width="860"></p>

<p align="center"><sub>深色是精度、橙色是速度，在较大的设计上对照 OpenROAD 与 OpenSTA；HPWL、合法性、pin access 与设计规则也都验证过。<a href="https://github.com/RayChang987/Attar/blob/main/docs/overview.md">测量方法</a>（英文）。</sub></p>

- **统一环境。** 来自 24 个基准测试套件（ISPD 2005-2024、ICCAD 2015 与 2025、MCNC、GSRC、IBM-HB+、NS3K、OpenROAD-flow-scripts）的 262 个设计，一次调用、一种格式即可载入，支持 LEF/DEF、Bookshelf、YAL 或 GSRC blocks；其中 155 个可做时序分析。算法就是“张量到位置”的函数：不需数据库 API，也不用 TCL。

支持哪些功能、多精确、多快，以及哪些要留给你的 P&R 工具，整理在一页：
[docs/overview.md](https://github.com/RayChang987/Attar/blob/main/docs/overview.md)（英文）。

## 内容总览

<p align="center"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/roadmap.svg" alt="三张卡片的路线图。数据：zoo 内 262 个设计：布局用的竞赛基准 ISPD 2005（8）、ISPD 2015（20）、ISPD 2018（10）、ISPD 2019（10）、ISPD 2024（5）、ICCAD 2015（8）、ICCAD 2025（13）、GSRC placement（4）；floorplan 用的 MCNC（10）、GSRC blocks（12）、IBM-HB+（28）；ASAP7（布局 15、floorplan 5）、Nangate45（8 与 8）、NS3K（布局 98）。引擎（已完成）：芯片尺寸、区块紧密排列（packing）、宏单元布局、IO 布局、全局布局、合法化、PDN 感知优化、详细布局、时钟树综合、全局布线（含 maze 阶段）、增量重新布线、热点修复、时序驱动布线、门尺寸调整、缓冲器插入与复制、移除缓冲器；尚未：合法化时考虑 LEF 的 edge spacing 与 row type、延迟平衡时钟树。评估（已完成）：HPWL、Steiner 线长、合法性（标出未检查的规则）、位移、密度溢出、RUDY、全局布线溢出、pin access、setup/hold 时序、GR 寄生、增量重新计算时序、传播时钟与 CRPR、slew／电容／fanout 限制、功耗。留给你的 P&R 工具：PDN 综合、详细布线、布线 DRC、sign-off" width="100%"></p>

所有引擎与评估器，以及它们对比 OpenROAD 与 OpenSTA 的精确度：
[docs/features.md](https://github.com/RayChang987/Attar/blob/main/docs/features.md)（英文）。

## 运行方式

<p align="center"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/flow.svg" alt="来源（LEF/DEF、Bookshelf、YAL、GSRC blocks）被浓缩成 Attar IR 并以 Design 载入 GPU；attar.algo 或你自己的算法改变它，attar.eval 负责度量，结果再回到你的算法；export 输出 DEF 给你自己的流程（OpenROAD、Innovus、ICC2 等）" width="100%"></p>

Attar 分成三个部分：

- **`Design`** 保存状态：netlist、位置与 floorplan，全部是 tensor。
- **`attar.algo`** 改变设计：floorplan、布局、时钟树与全局布线引擎，每个都可以换成你自己的。
- **`attar.eval`** 度量设计：线长、合法性、拥塞、时序与功耗。对应 OpenROAD 与 OpenSTA 的检查都移植自它们的源代码，不靠拟合。

多数情况不必另外 import：`d.place()`、`d.timing()` 与 `attar.Evaluator(d)` 就会用到它们。为 1.1 写的程序（`attar.naive`、`attar.timing` 等）在 1.3 之前仍可运行，但会出现警告：[从 1.1 升级](https://github.com/RayChang987/Attar/blob/main/docs/api.md#upgrading-from-11)。

Attar 如同量产流程，在电源网格（power grid）处将物理设计一分为二：

- **`before_fp`**：给定 netlist，决定芯片面积、IO pin 与宏单元（`d.floorplan()`）。
- **`after_fp`**：给定已固定的 floorplan 与 PDN，布局 cell，接着调整尺寸、插入缓冲器、布线并做时序分析（`d.place()`）。

每个设计都会说明它已有哪些信息及其来源，每个引擎也会说明它需要哪些信息：

```text
>>> d.status()
  ✅ netlist           def             12268 nets, 42885 pins
  ✅ cell_geometry     lef             12420 cells (12009 movable, 0 macros), 56 masters
  ✅ pdn               def             1815 wire and 4785 via shapes on M1, M2, M3
  ...
  ❌ placement         12009 movable cells unplaced  (snapshots: reference)
  -> only a placement is missing: place the design (or restore a snapshot), then d.export("out.def")
```

文档：[一页总览](https://github.com/RayChang987/Attar/blob/main/docs/overview.md) ·
[概念](https://github.com/RayChang987/Attar/blob/main/docs/concepts.md) ·
[引擎与评估器](https://github.com/RayChang987/Attar/blob/main/docs/features.md) ·
[基准测试](https://github.com/RayChang987/Attar/blob/main/docs/benchmarks.md) ·
[API](https://github.com/RayChang987/Attar/blob/main/docs/api.md) ·
[validation](https://github.com/RayChang987/Attar/tree/main/docs/validation)

## 图库

<table>
<tr>
<td colspan="2"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/demo_floorplan.gif" alt="Floorplan 模式：GSRC n100 在 85% 区块面积下规划两次：GP 加 LP 合法化会让 5 个宏单元落在核心外（不合法），B*-tree packing 则全部放入（合法）"></td>
</tr>
<tr>
<td colspan="2"><sub><b>Floorplan</b> GSRC n100：B*-tree packing 在 5.1 秒内将 100 个区块全部放入核心。</sub></td>
</tr>
<tr>
<td width="50%"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/eval_grov.png" alt="cva6 布局后，按 OpenROAD gcell 的全局布线负载着色"></td>
<td width="50%"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/eval_timing.png" alt="cva6 布局后：每个区块按其 cell 的最差 setup slack 着色，从浅色（大于 0）到深红（WNS -179 ps）"></td>
</tr>
<tr>
<td><sub><b>布线拥塞</b> cva6，2.4 秒完成布局。</sub></td>
<td><sub><b>时序</b> cva6：布局后的 setup slack，颜色越深越差；布局加时序分析 4.4 秒。</sub></td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/eval_placed.png" alt="ariane136 合法化后：合法，含 rail 与 PDN"></td>
<td><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/fp_n300.png" alt="GSRC n300 以 B*-tree packing 完成 floorplan，标示区块与 IO pin 之间最强的连线"></td>
</tr>
<tr>
<td><sub><b>合法布局</b> ariane136，含 rail 与 PDN，2.2 秒。</sub></td>
<td><sub><b>Floorplan</b> GSRC n300：300 个区块、569 个 IO pin，43 秒完成 packing。</sub></td>
</tr>
</table>

## 致谢

Attar 的布局器遵循 ePlace、[DREAMPlace](https://github.com/limbo018/DREAMPlace) 与 [Xplace](https://github.com/cuhk-eda/Xplace)；时序分析遵循 [OpenSTA](https://github.com/the-openroad-project/opensta)，检查则遵循 OpenROAD。它在 ASAP7 与 Nangate45 上对 [OpenROAD-flow-scripts](https://github.com/the-openroad-project/openroad-flow-scripts) 做过验证。基准测试来自 ISPD、ICCAD、GSRC 竞赛、MCNC 与 ORFS。

## 授权

<div align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-a8946f?style=for-the-badge" alt="MIT License"></a>
<br><br>
<sub>Copyright &copy; 2026 RayChang987 &nbsp;·&nbsp; 可自由使用、修改与分发；详见 <a href="LICENSE">LICENSE</a></sub>
<br><br>
<img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/logo.png" alt="Attar" width="180">
</div>
