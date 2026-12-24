<div align="center">

<img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/logo.png" alt="Attar: GPU-accelerated VLSI physical design in PyTorch" width="640">

將多樣的 P&R 基準測試濃縮成一個即插即用、跑在 GPU 上的 PyTorch 環境。<br>
以分鐘而非數天的時間，演進 VLSI 擺置、時序最佳化與繞線演算法。

[![Python](https://img.shields.io/badge/python-3.8%2B-d9622b?style=flat-square)](https://github.com/RayChang987/Attar/blob/main/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-d99a1e?style=flat-square)](https://pytorch.org)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/attar?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/attar)
[![Validated](https://img.shields.io/badge/validated%20against-OpenROAD-8f6a3f?style=flat-square)](https://github.com/RayChang987/Attar/blob/main/docs/features.md#evaluators)
[![Tests](https://img.shields.io/badge/tests-333%20passing-5f7f1e?style=flat-square)](https://github.com/RayChang987/Attar/tree/main/tests)
[![License](https://img.shields.io/badge/license-MIT-a8946f?style=flat-square)](https://github.com/RayChang987/Attar/blob/main/LICENSE)

[English](README.md) &nbsp;·&nbsp; **繁體中文** &nbsp;·&nbsp; [简体中文](README.zh-CN.md)

[快速開始](#快速開始) &nbsp;·&nbsp; [為什麼選 Attar](#為什麼選-attar) &nbsp;·&nbsp; [內容總覽](#內容總覽) &nbsp;·&nbsp;
[運作方式](#運作方式) &nbsp;·&nbsp; [圖庫](#圖庫) &nbsp;·&nbsp; [一頁總覽](https://github.com/RayChang987/Attar/blob/main/docs/overview.md)

</div>

## 快速開始

```bash
pip install attar
```

```python
import attar
d = attar.load('after_fp/orfs_asap7/aes', device='cuda')   # 從 zoo 載入，以張量形式放在 GPU 上
d.place()                                                   # 或用你自己的演算法設定 d.pos
print(attar.Evaluator(d).hpwl(), d.timing().wns)            # HPWL，以及與 OpenSTA 一致的 WNS
d.export('aes.def')                                         # 匯出回 OpenROAD、Innovus、ICC2 等
```

設計會在首次使用時從 [Attar zoo](https://huggingface.co/datasets/RayChang987/attar-zoo) 下載。GPU 上第一次執行時序分析會編譯 kernel（約兩分鐘，每台機器一次；Colab 則是每個 runtime 一次，除非 `TRITON_CACHE_DIR` 與 `TORCHINDUCTOR_CACHE_DIR` 指向會保留的資料夾）。沒有 GPU？所有功能也都能在 CPU 上執行，或在 Colab 試用以下範例：

| notebook | 內容 |
| --- | --- |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/timing_driven_colab.ipynb) | 十五行的時序驅動擺置：即下方示範 |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/latte_on_attar.ipynb) | **[DAC 2026] LATTE**：時序驅動 detailed placement，逐步拆解並對照論文主張（英文） |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/p11_attar_superblue18.ipynb) | **[DAC 2026] P11 + [DATE 2025] DATE25**：時序驅動 global placement，一次執行對照兩篇論文的主張（英文） |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RayChang987/Attar/blob/main/examples/colab/sroa_on_attar.ipynb) | **[ICCAD 2025] SROA**：用 GPU 換品質的 detailed placement，逐步拆解並對照論文主張（英文） |

<div align="center">
<img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/demo_placement.gif" alt="以十五行 Python 寫成的時序驅動擺置，在 cva6 與 swerv 上執行：先為線長擺置、做時序分析、依 slack 為 net 加權（如 OpenROAD 的全域擺置）、再擺置一次、再做時序分析" width="920">

<sub>15 行程式碼完成時序驅動擺置（<a href="examples/timing_driven.py">examples/timing_driven.py</a>）：
cva6 的 WNS 由 -195 ps 改善至 -75 ps，僅需 2.2 秒。</sub>
</div>

## 為什麼選 Attar

無論是你的程式碼或 AI agent 提出的點子，都能在數秒內驗證，不必等一整夜的 P&R；而且數字可信：每項指標都在同一份擺置上，和它所替代的工具比對過。

<p align="center"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/attar_vs_tools.png" alt="四張卡片，深色為精度、橘色為速度。全域繞線：線長誤差 0.9%，比 OpenROAD 快 7-22 倍。擺置寄生時序：最大 WNS 誤差 0.33%，在擺置迴圈中快 21-54 倍。全域繞線上的時序：在 OpenROAD 的繞線上完全一致，在繞線迴圈中快 6.5-16 倍。功耗：最大誤差 0.06%，在擺置迴圈中快 1.4-2.8 倍" width="860"></p>

<p align="center"><sub>深色是精度、橘色是速度，在較大的設計上對照 OpenROAD 與 OpenSTA；HPWL、合法性、pin access 與設計規則也都驗證過。<a href="https://github.com/RayChang987/Attar/blob/main/docs/overview.md">量測方法</a>（英文）。</sub></p>

- **統一環境。** 來自 24 個基準測試套件（ISPD 2005-2024、ICCAD 2015 與 2025、MCNC、GSRC、IBM-HB+、NS3K、OpenROAD-flow-scripts）的 262 個設計，一個呼叫、一種格式即可載入，支援 LEF/DEF、Bookshelf、YAL 或 GSRC blocks；其中 155 個可做時序分析。演算法就是「張量到位置」的函式：不需資料庫 API，也不用 TCL。

支援哪些功能、多精確、多快，以及哪些要留給你的 P&R 工具，整理在一頁：
[docs/overview.md](https://github.com/RayChang987/Attar/blob/main/docs/overview.md)（英文）。

## 內容總覽

<p align="center"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/roadmap.svg" alt="三張卡片的路線圖。資料：zoo 內 262 個設計：擺置用的競賽基準 ISPD 2005（8）、ISPD 2015（20）、ISPD 2018（10）、ISPD 2019（10）、ISPD 2024（5）、ICCAD 2015（8）、ICCAD 2025（13）、GSRC placement（4）；floorplan 用的 MCNC（10）、GSRC blocks（12）、IBM-HB+（28）；ASAP7（擺置 15、floorplan 5）、Nangate45（8 與 8）、NS3K（擺置 98）。引擎（已完成）：晶片尺寸、區塊緊密排列（packing）、巨集擺置、IO 擺置、全域擺置、合法化、PDN 感知優化、細部擺置、時脈樹合成、全域繞線（含 maze 階段）、增量重新繞線、熱點修復、時序驅動繞線、閘尺寸調整、緩衝器插入與複製、移除緩衝器；尚未：合法化時考慮 LEF 的 edge spacing 與 row type、延遲平衡時脈樹。評估（已完成）：HPWL、Steiner 線長、合法性（標出未檢查的規則）、位移、密度溢位、RUDY、全域繞線溢位、pin access、setup/hold 時序、GR 寄生、增量重新計算時序、傳播時脈與 CRPR、slew／電容／fanout 限制、功耗。留給你的 P&R 工具：PDN 合成、細部繞線、繞線 DRC、sign-off" width="100%"></p>

所有引擎與評估器，以及它們對比 OpenROAD 與 OpenSTA 的精確度：
[docs/features.md](https://github.com/RayChang987/Attar/blob/main/docs/features.md)（英文）。

## 運作方式

<p align="center"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/flow.svg" alt="來源（LEF/DEF、Bookshelf、YAL、GSRC blocks）被濃縮成 Attar IR 並以 Design 載入 GPU；attar.algo 或你自己的演算法改變它，attar.eval 負責量測，結果再回到你的演算法；export 輸出 DEF 給你自己的流程（OpenROAD、Innovus、ICC2 等）" width="100%"></p>

Attar 分成三個部分：

- **`Design`** 保存狀態：netlist、位置與 floorplan，全部是 tensor。
- **`attar.algo`** 改變設計：floorplan、擺置、時脈樹與全域繞線引擎，每個都可以換成你自己的。
- **`attar.eval`** 量測設計：線長、合法性、壅塞、時序與功耗。對應 OpenROAD 與 OpenSTA 的檢查都移植自它們的原始碼，不靠擬合。

多數情況不必另外 import：`d.place()`、`d.timing()` 與 `attar.Evaluator(d)` 就會用到它們。為 1.1 寫的程式（`attar.naive`、`attar.timing` 等）在 1.3 之前仍可執行，但會出現警告：[從 1.1 升級](https://github.com/RayChang987/Attar/blob/main/docs/api.md#upgrading-from-11)。

Attar 如同量產流程，在電源網格（power grid）處將實體設計一分為二：

- **`before_fp`**：給定 netlist，決定晶片面積、IO pin 與巨集（`d.floorplan()`）。
- **`after_fp`**：給定已固定的 floorplan 與 PDN，擺置 cell，接著調整尺寸、插入緩衝器、繞線並做時序分析（`d.place()`）。

每個設計都會說明它已有哪些資訊及其來源，每個引擎也會說明它需要哪些資訊：

```text
>>> d.status()
  ✅ netlist           def             12268 nets, 42885 pins
  ✅ cell_geometry     lef             12420 cells (12009 movable, 0 macros), 56 masters
  ✅ pdn               def             1815 wire and 4785 via shapes on M1, M2, M3
  ...
  ❌ placement         12009 movable cells unplaced  (snapshots: reference)
  -> only a placement is missing: place the design (or restore a snapshot), then d.export("out.def")
```

文件：[一頁總覽](https://github.com/RayChang987/Attar/blob/main/docs/overview.md) ·
[概念](https://github.com/RayChang987/Attar/blob/main/docs/concepts.md) ·
[引擎與評估器](https://github.com/RayChang987/Attar/blob/main/docs/features.md) ·
[基準測試](https://github.com/RayChang987/Attar/blob/main/docs/benchmarks.md) ·
[API](https://github.com/RayChang987/Attar/blob/main/docs/api.md) ·
[validation](https://github.com/RayChang987/Attar/tree/main/docs/validation)

## 圖庫

<table>
<tr>
<td colspan="2"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/demo_floorplan.gif" alt="Floorplan 模式：GSRC n100 在 85% 區塊面積下規劃兩次：GP 加 LP 合法化會讓 5 個巨集落在核心外（不合法），B*-tree packing 則全部放入（合法）"></td>
</tr>
<tr>
<td colspan="2"><sub><b>Floorplan</b> GSRC n100：B*-tree packing 在 5.1 秒內將 100 個區塊全部放入核心。</sub></td>
</tr>
<tr>
<td width="50%"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/eval_grov.png" alt="cva6 擺置後，依 OpenROAD gcell 的全域繞線負載著色"></td>
<td width="50%"><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/eval_timing.png" alt="cva6 擺置後：每個區塊依其 cell 的最差 setup slack 著色，從淺色（大於 0）到深紅（WNS -179 ps）"></td>
</tr>
<tr>
<td><sub><b>繞線壅塞</b> cva6，2.4 秒完成擺置。</sub></td>
<td><sub><b>時序</b> cva6：擺置後的 setup slack，顏色越深越差；擺置加時序分析 4.4 秒。</sub></td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/eval_placed.png" alt="ariane136 合法化後：合法，含 rail 與 PDN"></td>
<td><img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/gallery/fp_n300.png" alt="GSRC n300 以 B*-tree packing 完成 floorplan，標示區塊與 IO pin 之間最強的連線"></td>
</tr>
<tr>
<td><sub><b>合法擺置</b> ariane136，含 rail 與 PDN，2.2 秒。</sub></td>
<td><sub><b>Floorplan</b> GSRC n300：300 個區塊、569 個 IO pin，43 秒完成 packing。</sub></td>
</tr>
</table>

## 致謝

Attar 的擺置器遵循 ePlace、[DREAMPlace](https://github.com/limbo018/DREAMPlace) 與 [Xplace](https://github.com/cuhk-eda/Xplace)；時序分析遵循 [OpenSTA](https://github.com/the-openroad-project/opensta)，檢查則遵循 OpenROAD。它在 ASAP7 與 Nangate45 上對 [OpenROAD-flow-scripts](https://github.com/the-openroad-project/openroad-flow-scripts) 做過驗證。基準測試來自 ISPD、ICCAD、GSRC 競賽、MCNC 與 ORFS。

## 授權

<div align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-a8946f?style=for-the-badge" alt="MIT License"></a>
<br><br>
<sub>Copyright &copy; 2026 RayChang987 &nbsp;·&nbsp; 可自由使用、修改與散布；詳見 <a href="LICENSE">LICENSE</a></sub>
<br><br>
<img src="https://raw.githubusercontent.com/RayChang987/Attar/main/docs/images/logo.png" alt="Attar" width="180">
</div>
