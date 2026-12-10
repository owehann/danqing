<div align="center">

<img src="./assets/logo.png" alt="丹青叠璧 · Danqing Albers Mineral Seal" width="128" height="128" />

# 丹青 · Danqing

### 赋科研以丹青，守数据之本真
#### New color for discovery, faithful to every datum

<p>
  <a href="./README.md"><strong>English Documentation</strong></a> ·
  <a href="#-为什么做丹青">为什么做丹青</a> ·
  <a href="#-快速使用与零成本部署">快速使用与云部署</a> ·
  <a href="#-论文配色定调与-3434-套核验色库">论文配色定调与色库</a> ·
  <a href="#-agent-插件与-mcp-服务">Agent 插件与 MCP</a> ·
  <a href="#-软件署名与引用">软件署名</a>
</p>

[![Live Studio](https://img.shields.io/badge/在线工作台-danqing.onrender.com-C84B31?style=flat-square&logo=googlechrome&logoColor=white)](https://danqing.onrender.com)
[![CI Status](https://github.com/owehann/danqing/actions/workflows/ci.yml/badge.svg)](https://github.com/owehann/danqing/actions/workflows/ci.yml)
[![Deploy to Render](https://img.shields.io/badge/Render_免费云部署-%240_免绑卡蓝图-0D9488?style=flat-square&logo=render)](https://render.com/deploy?repo=https://github.com/owehann/danqing)
[![Palettes: 3,434 Verified](https://img.shields.io/badge/权威调色板-3%2C434_套溯源核验-C84B31?style=flat-square)](#-论文配色定调与-3434-套核验色库)
[![Plugin + MCP](https://img.shields.io/badge/Antigravity_%2B_MCP-danqing__mcp-0F766E?style=flat-square)](#-agent-插件与-mcp-服务)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-0284C7?style=flat-square)](./LICENSE)

</div>

<br/>

## ✨ 为什么做丹青

科研人与学生不该把宝贵的时间和心流浪费在反复凑十六进制色号、改完脚本重跑二十遍、盯着刺眼或发灰的配色越看越烦躁的内耗里。

**丹青（Danqing）** 免费开源地服务每一位研究者——不动分毫原始数据坐标、字体排版与实验像素，为 **R (`ggplot2`)**、**Python (`matplotlib` / `seaborn` / `scanpy`)**、**GraphPad Prism** 与 **Adobe Illustrator** 导出的 PDF 或 SVG 矢量图一键换上舒适、和谐、经得起审稿检验的科学配色。

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h3>📖 1.「论文配色定调」一键匹配</h3>
      <p>内置<strong>顶刊清朗、临床医学、高维组学、温润博物</strong>四大刊风预设及期刊/课题自由匹配（支持接入 <strong>Google Gemini 4（<code>Carbon / Neon / Hydrogen</code>）</strong>推理与内置视觉舒适度排序引擎），无需在数百套色板里盲目试错，整篇论文多图瞬间统一格调。</p>
    </td>
    <td width="50%" valign="top">
      <h3>🎯 2. 无损矢量引擎与原始证据护盾</h3>
      <p>深度解析 PDF 内容流与 SVG 样式表（严格满足 <code>预览 == 导出</code>），自动识别并物理锁定图表内嵌的 <strong>Western blot 条带、H&amp;E 病理切片、免疫荧光与电镜原图</strong>，导出前后逐字节一致。</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🎨 3. 7 大馆藏级核验色库（3,434 套 + 同源渐变）</h3>
      <p>囊括<strong>色盲无障碍标准</strong>（Okabe–Ito、Petroff、Paul Tol）、<strong>期刊与科研可视化</strong>（NPG/NEJM/Lancet、CNS 等彩度十二色、<code>pypalettes</code>）、<strong>世界艺术馆藏</strong>（大都会 <code>MetBrewer</code>、MoMA、精选设计色卡）、<strong>CC0 东方器物与和田三造《配色总鉴》</strong>及 <strong>Crameri v8.0 / cmocean</strong> 连续色阶，每套离散色卡均自带 7 阶同源连续与发散渐变。</p>
    </td>
    <td width="50%" valign="top">
      <h3>🤖 4. 十命令 CLI、16 工具 MCP、原生绘图钩子与全稿件门控</h3>
      <p>内置 <strong>10 个子命令 CLI</strong>、<strong>16 工具 MCP 服务（<code>danqing_mcp</code>）</strong>、<strong><code>danqing.mpl</code></strong>（Matplotlib / R <code>ggplot2</code> 导出钩子）、<strong>GitHub CI Action（<code>action.yml</code>）</strong>与 <strong>M1–M5 全稿件质控器</strong>；Web 工作台 v4.0 新增「稿件质控台」与双盲「O6 心理物理实验台」（100% 纯内存密码学隔离）。</p>
    </td>
  </tr>
</table>

<br/>

<div align="center">
  <img src="./assets/icon_system.png" alt="丹青叠璧 · Danqing Albers Mineral Seal 视觉识别系统" width="880" />
</div>

<br/>

---

## v1.3.0 新特性 — R + Python 闭环脚本自愈、混合机制示意图、微图表与 SciTruth-Visual-Bench v2.0

<div align="center">
  <img src="./assets/scitruth_visual_bench_v2_showcase.png" alt="SciTruth-Visual-Bench v2.0 自动化视觉审计对照展示 — Danqing v1.3.0" width="880" />
</div>

<br/>

- **R (`ggplot2`) + Python (`matplotlib`) 闭环代码自愈（`script_repair.py` + `svg_canvas_forensics.py`）**：基于矢量 SVG/PDF 画布法医检测（投影字号下限 `< 7.0 pt`、多 `<tspan>` 与轮廓化字形重叠、原始蛇形变量名 `decodeification`、统计诚实门控、实体 `APCA < 45` 对比度），定位根因并回写源绘图脚本。
- **混合矢量机制示意图引擎（`schematic_engine.py`）**：校验证明图谱 JSON、按实体词典绑定低疲劳色板（`APCA >= 45`），可选调用 **Nano Banana 3** 生成纯净图标贴片（默认附带确定性矢量回退），渲染零遮挡分层矢量电路图。
- **三线微图表编译器（`table_micrographics.py`）**：同步输出内嵌 `ci_forest` 置信区间、`progress_bar` 评分条与 `quantile_heatcell` 热色块的 SVG、LaTeX（`booktabs` + `tikz`）与 `.docx` 三线表。
- **交付档案路由与 3 页原型门禁（`deliverable_router.py`）**：覆盖 `P1–P5` 交付场景（`P1_REPRO_AUDIT` 至 `P5_FAST_EXPLORATION`），并在扩写整套幻灯片前执行 3 页原型质量闸门（`enforce_prototype_3slide_gate`）。
- **20-Case `SciTruth-Visual-Bench v2.0`（`benchmarks/scitruth_visual_bench_20.py`）**：在 20 个公开测试集（`8` 项 R `ggplot2`、`8` 项 Python `matplotlib`、`2` 项混合机制图、`2` 项微图表）上，确定性门禁通过率从 **`0.25 -> 1.00`**（零碰撞）与 **`0.00 -> 1.00`**（统计诚实、变量去代码化、实体色一致性 `APCA >= 45`、投影字号下限 `>= 7.0 pt`）。接入 **Google Gemini 4（`Carbon / Neon / Hydrogen`）+ Nano Banana 3** 实测跨模态评审（`gemini-4-neon`，`4/4` 全胜），均分从 **`2.875 -> 7.575 / 10`**（R 配对斜率图 `3.5 -> 7.0`、Python 空间图 `2.0 -> 9.3`、混合示意图 `3.0 -> 7.0`、微图表 `3.0 -> 7.0`），单篇实测成本仅 **`$0.014261`（约 `~$0.015/paper`）**。

---

## 🚀 快速使用与零成本部署

### 方式一：打开网页直接使用（永久免费）
在桌面浏览器（宽度 `≥ 600 px`）直接访问：**[https://danqing.onrender.com](https://danqing.onrender.com)**

### 方式二：本地工作台启动（3 条命令）

```bash
pip install -e ".[dev]"
(cd web/frontend && pnpm install && pnpm build)
./scripts/start_studio.sh
```

浏览器打开 `http://127.0.0.1:8765`。

### 方式三：免账号临时分享或自建 \$0 云实例

```bash
./scripts/share_public.sh          # 生成 https://*.trycloudflare.com 公网加密链接 ($0)
./scripts/share_public.sh --lan    # 同一实验室 / 校园 Wi-Fi 局域网高速模式 ($0)
```

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/owehann/danqing)

---

## 🎨 论文配色定调与 3,434 套核验色库

在右侧调色板栏顶部点击 **「论文配色定调」**，即可按投稿刊风（`顶刊清朗` / `临床医学` / `高维组学` / `温润博物`）或自由输入课题方向，自动根据当前图表的组别数量与连续热图结构筛出最舒适耐看的 3 套推荐方案。全库每套色板均附带 7 阶同源连续与发散色阶（`paired_sequential_stops` / `paired_diverging_stops`），让多栏离散图与热图自然呼应。

| 分类 | 数量 | 代表配色与学术/馆藏溯源 |
| :--- | :---: | :--- |
| **色盲友好（Accessible）** | `16` | Okabe–Ito、Petroff 6/8/10（*IEEE VIS / Matplotlib 3.10*）、IBM Safe、Paul Tol 全系列、CARTO Safe |
| **期刊与现代数据科学（Journal）** | `728` | 22 套纯正 CNS 等彩度低疲劳系列（*Nature Immunology*、*Cell Spatial Atlas*、*Science Translational*、*Cancer Discovery*、*Nature Medicine*）、NPG/AAAS/NEJM/Lancet/JAMA/JCO（`*-inspired`）、LocusZoom、Observable 10、Scanpy 10 与统计可视化色库 |
| **世界馆藏与自然设计（Museum）** | `2,094` | 大都会博物馆 `MetBrewer`（CC0）、现代艺术博物馆 `MoMAColors`（MIT）、`PNWColors`、`NatParksPalettes`、`nice-color-palettes` 及精选艺术/设计色卡（MIT） |
| **东方器物与和田三造（Eastern）** | `252` | 克利夫兰艺术博物馆 48 幅 CC0 藏品确定性提取 24 套矿物色（汝钧青瓷、赵孟頫青绿山水、赤富士等）+ 和田三造 1933《配色总鉴》228 套经典组合（MIT） |
| **单细胞/空间多簇（Many Colors）** | `13` | Polychrome 36、Green-Armytage 25、Scanpy 20、Zeileis 28 / Ultra-Cluster 64、Kelly 22、Glasbey + 动态多簇扩展 |
| **连续与发散色阶（Continuous）** | `325` | 6 套 CNS 白底专用连续/双向色阶（`cns_ramp_*`、`cns_div_*`）、Crameri v8.0 科学色阶（`batlow`、`lipari`、`navia`、`vik`、`roma`）、`cmocean`、Viridis/Cividis、ColorBrewer 2.0，发散色阶自动锁定零点 |
| **学科常规约定（Conventions）** | `6` | COSMIC SBS-6 突变谱、曼哈顿图染色体双色、火山图 `Up/Down/NS`、细胞周期 `G1/S/G2M`、拷贝数 `Gain/Loss/Neutral`、四碱基 `A/C/G/T` |

---

## 🤖 Agent 插件、16 工具 MCP、原生钩子与 CI Action

本仓库（`v1.3.0`）内置标准 **Google Antigravity 插件清单**（[`plugin.json`](./plugin.json) + [`mcp_config.json`](./mcp_config.json) + [`skills/danqing/SKILL.md`](./skills/danqing/SKILL.md)）、**16 工具 MCP 标准服务端**（`danqing-mcp` / `python -m danqing.mcp_server`）、**10 子命令 CLI**（`danqing inspect`、`recolor`、`compile-layout`、`audit-table`、`audit-cross-modal`、`audit-manuscript`、`compile-manuscript`、`verify-cert`、`audit-visual`、`audit-vlm`）与根目录 **GitHub CI Action**（[`action.yml`](./action.yml)）：

- **图表与纤维束渲染**：`danqing_open_studio`、`danqing_inspect_figure`、`danqing_match_manuscript_palettes`、`danqing_recolor_figure`（严格 `APCA >= 45`、`4 × 4 pt` 微孔径散点纤维、`/DqPT*`/`/DqDS*`、受门控 Rank-2 `O7` 荧光 LUT）、`danqing_list_styles`、`danqing_list_palettes`、`danqing_app_preview`、`danqing_app_export`
- **多栏重排与表格法医核算**：`danqing_compile_layout`、`danqing_audit_layout`、`danqing_compile_table`、`danqing_audit_table`（`GRIM`、Theorem 4b $k$ 项子量表 `Analytic-GRIMMER`、`Bhatia–Davis`、`statcheck`）
- **跨模态与全稿件门控（`M1–M5`）**：`danqing_audit_cross_modal`（`CM1–CM3`）、`danqing_audit_manuscript`（`M1` 跨图同色一致性、`M2` `\includegraphics` 字号坍缩、`M3` 单图 `G0–G6`/五轴检测、`M4` 表格/正文法医核算、`M5` `CM1–CM3` 校验，输出 HTML 审稿报告与相对路径通行证 `.cert.json`）、`danqing_compile_manuscript`（全稿跨图标签同色统一）、`danqing_verify_certificate`

```python
import danqing.mpl

danqing.mpl.use(palette_id="okabe_ito", apca_floor=45.0)
danqing.mpl.export_r_ggplot_hook("danqing_theme_hook.R")
```

```yaml
- uses: owehann/danqing@v1
  with:
    manuscript-dir: paper/manuscript/latex
    fail-on-anomaly: "true"
```

---

## 📝 软件署名与引用

本项目由 **Xinyin Han**（[@owehann](https://github.com/owehann)）设计开发并开源维护。若丹青为你节省了论文改图与审稿质控的时间，欢迎在致谢或软件引用中署名（GitHub 右侧栏 **Cite this repository** 按钮可直接读取 [`CITATION.cff`](./CITATION.cff)）：

```bibtex
@software{han2026danqing,
  author       = {Han, Xinyin},
  title        = {{Danqing: Lossless Scientific Figure, Table \& Manuscript Gatekeeper Studio}},
  year         = {2026},
  version      = {1.3.0},
  url          = {https://github.com/owehann/danqing},
  license      = {Apache-2.0}
}
```

- **核心代码与视觉资产**：[Apache License 2.0](./LICENSE) — Copyright © 2026 Xinyin Han（零 GPL/AGPL 运行时依赖）。
- **调色板文献与公开数据集溯源**：详见 [`NOTICE`](./NOTICE) 与 [`core/danqing/palettes/VERIFICATION.md`](./core/danqing/palettes/VERIFICATION.md)。
