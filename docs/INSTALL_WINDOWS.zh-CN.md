# AlphaBazaar Windows 安装教程

照着做大约 20～30 分钟，多数时间在等下载。不需要会写代码。

> **测试状态**：安装、编译、模型推理已在 Windows 11 上跑通；也在实机普通局里验证了悬浮窗、卡牌黄光和刷新按钮黄光。还没有长时间游玩测试，也没有逐个页面验证。遇到问题请到 GitHub 提 issue，并附上报错文字。

## 先看这几条

- 目前**只支持 Vanessa**，换别的英雄不会给建议。
- 默认是**「仅提示」**：AI 把推荐的卡牌或按钮标成黄光，由你自己点。
- **不要点悬浮窗上的「自动打」。** 它会替你操作游戏，只供离线研究和本地实验。在官方在线排位里使用自动化操作可能违反游戏用户协议，有**封号风险**，后果自负。
- 任何第三方插件都不是官方支持的，「仅提示」也请自行评估。
- 需要 64 位 Windows 10 或 11、Steam 版《The Bazaar》、约 3 GB 空闲空间。不需要显卡，用 CPU 就行。

## 第 1 步：安装 .NET 9 SDK

1. 打开 <https://dotnet.microsoft.com/download/dotnet/9.0>。
2. 在 **SDK** 那一栏（不是 Runtime）点 Windows 的 **x64** 安装包，下载后一路下一步。

## 第 2 步：安装 Python

1. 打开 <https://www.python.org/downloads/windows/>，下载 **Python 3.12 或 3.13** 的 **Windows installer (64-bit)**。
2. 安装时先勾选窗口底部的 **Add python.exe to PATH**，再点 Install Now。

已经有 64 位的 Python 3.10 或更新版本就跳过。插件的依赖装在它自己的文件夹里，不会影响你原来的 Python。

## 第 3 步：给游戏装 BepInEx 5

BepInEx 是加载插件用的框架。如果你已经在用基于 BepInEx 5 的插件，多半已经装好了，可以直接到第 4 步，安装脚本会检查。

1. 打开官方发布页 <https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.5>，下载 **`BepInEx_win_x64_5.4.23.5.zip`**。不要下 x86，也不要下 BepInEx 6。
2. 在 Steam 里右键 *The Bazaar* → **管理** → **浏览本地文件**，打开游戏文件夹。
3. 把压缩包里的**全部内容**解压到这里。解压后，`winhttp.dll`、`BepInEx` 文件夹和 `TheBazaar.exe` 应该在同一层。
4. 从 Steam 启动一次游戏，进到主菜单后退出。`BepInEx` 文件夹里出现 `LogOutput.log` 就说明装好了。

## 第 4 步：下载 AlphaBazaar

1. 打开 <https://github.com/dgyzmyx649/AlphaBazaar>，点绿色的 **Code** → **Download ZIP**。
2. 解压到一个固定的位置，比如 `D:\AlphaBazaar`。以后每次都从这里启动，不要放在桌面的临时文件夹或压缩包里直接运行。

## 第 5 步：双击安装

1. **先退出游戏。**
2. 双击文件夹里的 **`setup_windows.bat`**。如果弹出「Windows 已保护你的电脑」，点「更多信息」→「仍要运行」。

脚本会自动找到游戏、编译插件、下载 Python 依赖和模型权重（约 133 MB）、把插件放进游戏，最后做一次自检。看到绿色的 **安装完成** 就好了。

缺东西时，脚本会用红字告诉你缺什么、去哪里下。补齐后再双击一次即可，做过的下载不会重来。

**找不到游戏？** 直接把游戏文件夹拖到 `setup_windows.bat` 上松手。或者在 AlphaBazaar 文件夹的地址栏输入 `cmd` 回车，再运行：

```bat
setup_windows.bat -Game "D:\SteamLibrary\steamapps\common\The Bazaar"
```

**权重下载太慢？** 用浏览器或下载工具下载 [`alphabazaar-v4-28m-weights.tar.gz`](https://github.com/dgyzmyx649/AlphaBazaar/releases/download/v4.0/alphabazaar-v4-28m-weights.tar.gz)，**不用解压**，放到 AlphaBazaar 文件夹里（和 `setup_windows.bat` 同一层），再双击一次安装。

**Python 依赖下载太慢？** 换成清华镜像：

```bat
setup_windows.bat -PipIndex https://pypi.tuna.tsinghua.edu.cn/simple
```

## 第 6 步：开始用

1. 从 Steam 启动游戏。
2. 双击 **`run_advisor_windows.bat`**，等大约半分钟，窗口里出现 `[提示]` 或 `[day ...]` 就是加载好了。**玩的时候不要关这个窗口**，可以最小化。
3. 用 **Vanessa** 开一局**普通局**。左上角会出现可以拖动的 AlphaBazaar 悬浮窗，推荐的动作会亮黄光，你自己点。

启动脚本不会替你点菜单，也不会替你开新局。一局打完后它会等你开下一局。

- 悬浮窗上的 **关闭 / 仅提示** 可以随时切换。旁边就是「自动打」，小心误点；点到了就马上点回「仅提示」。
- 卖 Cinders 这类「卖出时加强最左边物品」的战利品时，如果需要先挪牌，黄光会先亮在**要挪到最左的牌**上，挪好后再亮要卖的牌。
- 仓库打开时会挡住商店和按钮，这时刷新、离开按钮不亮黄光是正常的。
- 停止：在黑色窗口里按 `Ctrl+C`，或直接关掉窗口。
- 打**排位局**时要在命令行里用 `run_advisor_windows.bat -Ranked` 启动，否则悬浮窗会显示「这是排位局，当前按普通局启动」，不给建议。排位局里更不要点「自动打」。

## 更新

- **游戏更新后**：退出游戏，再双击一次 `setup_windows.bat`。启动脚本发现游戏程序变了，也会提醒你重新安装。
- **AlphaBazaar 更新后**：下载新的 ZIP，解压到新文件夹，把旧文件夹里的 `alphabazaar-v4-28m-weights.tar.gz` 复制过去（省得重新下载），再双击 `setup_windows.bat`。

## 常见报错

| 看到的情况 | 怎么办 |
| --- | --- |
| 没有 .NET 9 SDK | 装成了 Runtime。回到第 1 步，下载 **SDK** 那一栏的 x64 安装包。 |
| 没有 64 位的 Python | 重新运行 Python 安装包，勾选 Add python.exe to PATH。输入 `python` 却弹出微软商店，说明还没真正装上。 |
| BepInEx 不完整：缺 winhttp.dll | 没解压全，或被杀毒软件隔离了。重新解压，并在杀毒软件的隔离区里确认。 |
| 桥接程序编译失败 | 第一次编译要联网下载 NuGet 包，检查网络或代理。提示文件被占用时，先关掉 AlphaBazaar 的黑色窗口。 |
| 插件编译失败，有 `error CS…` | 游戏更新后接口变了，需要等作者适配。请把 error 那几行发到 issue。 |
| No matching distribution found for torch | PyTorch 还不支持你的 Python 版本。装 3.12 或 3.13，删掉 AlphaBazaar 里的 `.venv` 文件夹，再安装一次。 |
| `WinError 126`，或加载 `c10.dll` 失败 | 装微软的 VC++ 运行库：<https://aka.ms/vs/17/release/vc_redist.x64.exe>，重启后再试。 |
| 权重包校验不一致 | 没下载完整。删掉 `alphabazaar-v4-28m-weights.tar.gz` 后重来。 |
| `size mismatch for …` | 权重和配置的版本不一致，见下面「v4.0 和 v0.1 权重」。 |
| 写不进游戏目录 | 先退出游戏。还不行就右键 `setup_windows.bat` → 以管理员身份运行。 |
| 游戏里没有悬浮窗 | 要进到一局里才会显示。还没有的话，用记事本打开游戏目录的 `BepInEx\LogOutput.log`，搜索 `AlphaBazaar`：完全没有，说明 BepInEx 或插件没加载；有红色 Error，请发到 issue。 |
| 悬浮窗一直是「等待下一个可决策页面」 | 确认黑色窗口还开着、没有报错。战斗中和部分页面本来就没有建议。 |
| 悬浮窗显示「只支持 Vanessa」 | 换 Vanessa 开局。 |
| 停在同一页，黄光过一会儿就灭了 | 看看黑色窗口是不是关了或报错了，建议要靠它持续刷新。2026-12-23 之前的版本 60 秒后会熄灭，请更新。 |
| 左上角被其他插件的弹窗挡住 | 先关掉那个弹窗，或者把 AlphaBazaar 悬浮窗拖到别处。 |

还是不行，请到 [Issues](https://github.com/dgyzmyx649/AlphaBazaar/issues) 描述问题，附上窗口里的文字、`runtime\bridge_stderr.log` 和 `BepInEx\LogOutput.log`。这些日志里可能有你的 Windows 用户名，发之前可以先替换掉。

## 占用空间与卸载

每局的记录存在 AlphaBazaar 文件夹的 `.cache` 和 `runtime\runs` 里，会慢慢变大，不需要可以直接删。

**卸载 AlphaBazaar：**

1. 关掉黑色窗口，退出游戏。
2. 在游戏文件夹里删掉这两个文件夹：
   - `BepInEx\plugins\BazaarStateDump`
   - `BepInEx\bazaar_state`
3. 删掉整个 AlphaBazaar 文件夹。

**连 BepInEx 一起卸载**（其他插件也会全部失效）：再删掉游戏文件夹里的 `BepInEx` 文件夹、`winhttp.dll`、`doorstop_config.ini`、`.doorstop_version` 和 `changelog.txt`（有哪个删哪个）。删错了可以在 Steam 里验证游戏文件完整性，把游戏自己的文件补回来。

## v4.0 和 v0.1 权重

**用 v4.0 就好**，安装脚本下载的就是它。

v0.1 是历史版本，它的权重不能直接放进现在的代码：仓库里的 `runtime\model\policy_config.json` 描述的是 v4.0 的网络，混用会报 `size mismatch`。想用 v0.1 对比的话：

1. 先按上面的步骤装好 v4.0。
2. 下载 [`alphabazaar-v0.1-weights.tar.gz`](https://github.com/dgyzmyx649/AlphaBazaar/releases/download/v0.1.0/alphabazaar-v0.1-weights.tar.gz)，解压到 `runtime` 文件夹，覆盖同名文件。
3. 用 v0.1.0 版本的这两个文件，覆盖 `runtime\model` 里的同名文件：
   [`policy_config.json`](https://raw.githubusercontent.com/dgyzmyx649/AlphaBazaar/v0.1.0/runtime/model/policy_config.json)、[`trial`](https://raw.githubusercontent.com/dgyzmyx649/AlphaBazaar/v0.1.0/runtime/model/trial)（没有扩展名）。

换回 v4.0：重新下载一份 AlphaBazaar 再装，最不容易弄混。
