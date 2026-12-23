# AlphaBazaar — In-Game Advisor HUD & RL Agent Plugin

> 本地 CPU 即可运行的《大巴扎（The Bazaar）》强化学习 AI 插件（Vanessa 专精），支持 **游戏内可拖动黑金小悬浮窗 + 推荐卡牌/按钮呼吸感黄光提示**，一键切换 **关闭 / 仅提示（军师模式）/ 自动打**。
>
> **最新更新：`v4.0`（V4 28M 架构重构版）** —— 单主干 Pre-LN Entity-Transformer（8 层 / 512 维 / 8 头 / 27.67M），原生内置卖战利品挪最左目标、无 ID 卡牌 AST 编码、动态遭遇池扩至 `PK=48` 并修复旧模拟器遭遇池泄漏 Bug。
>
> **2026-12-23 插件更新（权重不变，仍用 `v4.0`）**：新增 Windows 支持；适配当前游戏版本；刷新 / 离开按钮补上黄光；卖战利品前先用黄光标出要挪到最左的牌；停留再久黄光也不会消失；「仅提示」不再替你点菜单或开新局。**老用户需要重新运行一次安装脚本**，见下方「更新」。
>
> **AlphaBazaar** is a local CPU-only Reinforcement Learning plugin for *The Bazaar* (Vanessa specialist), featuring a **draggable dark-gold in-game HUD**, **golden glow highlights** on recommended cards/buttons, and live **Off / Advisor / Auto** mode switching.

---

## 更新路线图 / Roadmap

1. **STEP 1 · 模型结构规整化 + 修 Bug（✅ 已完成 — 本期 `v4.0` 发布）**
   - 推倒重写为单主干 `Pre-LN Entity-Transformer`（`d=512, L=8, H=8, 27.67M`，`RMSNorm + QK-Norm + 10 类空间位置偏置 + SwiGLU`）；
   - 砍掉双主干（常规 + `econ`）、外挂 3 层 `BoardContext`、运行时 monkey-patch 与外挂 `sell_lora`；
   - 原生内置卖牌目标（`sell_row / ent_sold / opt_ent`），彻底修复 `v0.1` 漏掉卖战利品挪最左模块的问题；
   - 卡牌改用无 ID AST 编码（支持跨版本平滑迁移）+ 独立轻量遭遇嵌入表；
   - 遭遇池从 `PK=16` 扩至 `PK=48`（64 采样），并修复旧模拟器遭遇池泄漏 Bug。
2. **STEP 2 · 调整训练策略 / Loss（🚧 攻关中）**
   - 重点解决「阵容转型能力缺失（大核出场率与转型测试仍偏低）」与「训练目标导致的长期视野不足（短视循环）」两个核心问题。
3. **STEP 3 · 训练新版多英雄模型（⏳ 排期中）**
   - 待前两步站稳后，在统一 V4 架构上扩展训练更多英雄。

---

## 核心特性 / Features

- **黄光军师模式（默认推荐 / Advisor Mode）**：AI 实时读取当前商店、事件、升级与阵容局面，在推荐选中的卡牌或按钮（买 / 卖 / 刷新 / 离开 / 商人 / 野怪等）上叠加呼吸感金黄色外发光框；卖出给最左侧永久加属性的战利品时，黄光会先亮在应挪至最左的目标上，挪好后再亮要卖的牌，由你自己手动点击。
- **游戏内小悬浮窗（In-Game HUD）**：黑金半透明游戏内悬浮窗，可自由拖动、一键折叠：
  - 实时显示 **Top 1–3 推荐动作与置信度进度条**、当前阶段与胜场估值；
  - 顶部三档按钮实时切换：**`关闭`** / **`仅提示`** / **`自动打`**，无需重启脚本。
- **纯本地 CPU 推理**：PyTorch 本地推理 + C# 战前摆位与模拟器桥接，无需云端 API，开箱即用。

---

## 免责声明 / Disclaimer

- 本项目**默认并强烈推荐使用「仅提示（军师模式）」**，仅做本地局面分析与画面高亮提示，不向游戏发送任何操作指令。
- 「自动打（托管模式）」仅供离线研究与本地实验测试。在官方在线排位模式中使用自动化操作可能违反游戏用户协议并存在封号风险，请自行评估并承担责任。
- 本仓库**不包含任何官方游戏 DLL 或版权美术资源**，编译脚本仅从你本地已安装的 Steam 游戏目录读取引用。

---

## 目录结构 / Repository Layout

```text
├── plugin/                  # BepInEx 插件（StateDumpPlugin.cs：状态桥接 + 黄光高亮 + 悬浮窗 HUD）
├── bridge/                  # C# 沙盒与实机桥接（LiveRl/*.cs + BazaarSandbox，含 PK=48 与遭遇池修复）
├── python/
│   ├── live_rl/             # 推理驱动（drive.py, bridge.py，原生支持 V4 与旧版 v0.1 权重）
│   └── bazaar_plugin/       # 状态读写与节拍控制
├── runtime/                 # 最小推理模型代码（v4_policy.py / v4_card_tables.py 等）与配置
├── docs/                    # Windows 安装教程
└── scripts/                 # 一键编译安装与启动脚本（macOS：setup.sh, run_advisor.sh；Windows：setup.ps1, run_advisor.ps1）
```

---

## 快速开始（macOS）/ Quick Start

### 1. 环境依赖
- 已通过 Steam 安装 *The Bazaar* 且配置好 BepInEx 5（macOS 可直接参考 `plugin/bepinex_mac/build_install.sh`）
- [.NET 9 SDK](https://dotnet.microsoft.com/download/dotnet/9.0)
- Python 3.10+

### 2. 一键编译并安装插件
```bash
chmod +x scripts/*.sh
./scripts/setup.sh
```
> 若游戏不在默认 Steam 目录，可在运行前指定：`BAZAAR_GAME="/path/to/The Bazaar" ./scripts/setup.sh`

### 3. 放入模型权重（GitHub Releases）
从本仓库 **Releases** 页面下载 **V4 28M** 模型权重包（`alphabazaar-v4-28m-weights.tar.gz`）并解压到 `runtime/` 下：
- `runtime/model/model.pt`（AlphaBazaar V4 28M 重构版权重，约 137 MB，内置多版本 AST 卡牌表）
- `runtime/model/opponent_copies.tsv`
- `runtime/placer/{model.pt, critic.pt, card_text_emb.pt}`（Placement v3 摆位模型，约 14 MB）
- `runtime/data/{vocab_19_2.db, ghost_pool.jsonl}`

### 4. 启动游戏并开启黄光军师
重启 *The Bazaar*，运行下面的命令，再用 Vanessa 开一局普通局（已经在局里也可以）：
```bash
./scripts/run_advisor.sh
```
脚本不会替你点菜单，也不会替你开新局。打排位局时用 `./scripts/run_advisor.sh --mode ranked` 启动，否则不给建议。

游戏左上角会出现可拖动的 **AlphaBazaar** 悬浮窗，默认处于 **「仅提示」** 模式：推荐动作会以呼吸感金黄光标出，你也可以随时在悬浮窗上切换 **`关闭` / `仅提示` / `自动打`**（「自动打」会替你操作，有封号风险，见上方免责声明）。

### 5. 更新
游戏更新后，或者本仓库更新后：停掉脚本（`Ctrl+C`）并退出游戏，然后运行：
```bash
git pull
./scripts/setup.sh
```
权重不用重新下载。如果当初是下载 ZIP 而不是 `git clone`，就下载新的 ZIP，把旧文件夹 `runtime/` 里的权重复制过去，再运行 `./scripts/setup.sh`。

> 2026-12-23 的更新在 Windows 11 实机测试过。macOS 用的是同一套插件和推理代码，但还没有在 Mac 上实机验证，遇到问题请提 [issue](https://github.com/dgyzmyx649/AlphaBazaar/issues)。

---

## 快速开始（Windows）/ Quick Start (Windows)

1. 安装 [.NET 9 SDK](https://dotnet.microsoft.com/download/dotnet/9.0)、64 位 Python 3.10+，并给游戏装好 [BepInEx 5 (x64)](https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.5)。
2. 退出游戏，双击 `setup_windows.bat`：自动查找 Steam 里的游戏、编译安装插件、下载 V4 权重并自检。
3. 启动游戏，双击 `run_advisor_windows.bat`，用 Vanessa 开一局（默认「仅提示」，不会替你点菜单或开新局）。

**从零开始的详细步骤、常见报错和卸载方法：[Windows 安装教程](./docs/INSTALL_WINDOWS.zh-CN.md)**

---

## 版本与评测说明 / Releases & Benchmarks

### `v4.0` — AlphaBazaar V4 28M 重构版（当前推荐）
- **英雄支持**：Vanessa（当前版本专精）
- **架构**：单主干 `Pre-LN Entity-Transformer`（8 层 / 512 维 / 8 头 / 27.67M，`RMSNorm + QK-Norm + 10 类空间位置偏置 + SwiGLU`），原生内置卖牌目标，动态遭遇池 `PK=48` + 遭遇池泄漏 Bug 修复
- **离线评测对比**：
  - **自然对局**（`G2_Natural`, n=200）：场均 **`8.985 胜` / 十胜率 `67.5%`**（对标 `v0.1` 均胜持平、十胜率 `+3.1pp`；双方存活过第 12 天的对局 `9.360` 胜反超内部 `V2.1` 的 `9.146` 胜）
  - **残局接手改善**（对比内部 `V2.1`）：中途接手人类第 9–11 天残局十胜率 **`31.0% → 46.5%`（`+15.5pp`）**；第 6–8 天接手 **`+0.485 胜`**
  - **禁用常用 Top-3 核**（`G3b`）：**`+0.450 胜`**（`6.317 → 6.767`）
- **已知局限（STEP 2 攻关中）**：自然对局目前仍高度偏好皮皮虾（约 80%），商店刷出传统大核时的主动转型能力与长期视野仍在迭代解决中。

### `v0.1.0` — 初版公开发布（历史归档）
- 94 局实机排位从钻石一路打到全球传说 **`#5,903`**（钻石前 33 局场均 `8.94 胜`、十胜率 `63.6%`、PvP 胜率 `73.2%`），旧双主干 33 MB 架构（未打包卖战利品挪最左模块）。

---

## License / 开源协议（非商用）

- **代码与插件**：[PolyForm Noncommercial License 1.0.0](./LICENSE)（个人学习、游玩、研究完全免费，**严禁任何商业用途、付费打包或转售**）
- **预训练模型权重（Releases）**：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)（署名-非商业性使用-相同方式共享）
