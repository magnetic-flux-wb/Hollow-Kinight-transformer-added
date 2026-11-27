# Hollow Knight RL 训练环境（wb）

在原项目 `Hollow-Knight-Neural-Network` 的基础上，新增的一套**独立、可复现、不修改原文件**的训练环境。
原项目的 `Python/`、`C#/`、`Checkpoints/` 等文件一个字节都没有改动；本环境产生的全部内容都在
`wb/` 内（虚拟环境、配置、脚本、日志、权重、曲线）。

---

## 1. 当前机器的状态

环境已按本机实际情况配置并验证：

| 项目 | 状态 |
| --- | --- |
| Python | 3.14.10（`wb/venv` 独立虚拟环境） |
| torch | 2.14.1+cu130（CUDA 可用） |
| GPU | NVIDIA RTX 5070 Ti Laptop（sm_120，12 GB） |
| 游戏 | `D:\SteamLibrary\steamapps\common\Hollow Knight`（Steam appid 367520） |
| 一键启动游戏 | 网页按钮通过 Steam 拉起游戏并确认 BepInEx 加载了 DataExtractor（实测 18 秒就绪） |
| ViGEmBus 驱动 | 已安装并运行（v1.17.333，虚拟手柄实测可用；可选升级 1.22） |
| BepInEx | 已安装 5.4.23.3（游戏目录，`check.py` 通过） |
| DataExtractor mod | 已安装到 `BepInEx\plugins`，哈希与仓库 DLL 一致 |
| 网页控制台 | <http://127.0.0.1:8000>，打开不训练，确认后才开始；支持暂停/保存/停止/学习率 |
| TensorBoard | 2.20.0，训练自动记录到 `runs/tb/`，服务 http://127.0.0.1:6006 |
| 训练报告 | 一键生成到 `wb/报告/`，含损失/胜率图表与末尾的分析建议 |

> 也就是说：**训练环境已就绪**。唯一需要你做的就是：启动游戏 → 进入
> Hall of Gods 的 Hornet Protector（Attuned）→ 运行 `train.bat`。
> 游戏目录中的 BepInEx/插件是本环境唯一放在 wb 之外的东西，卸载用 Steam「验证文件完整性」。

---

## 2. 目录结构

```text
wb/
├─ config.toml               # 唯一需要改的配置文件（路径、超参、控制台、TensorBoard）
├─ requirements.txt          # 直接依赖（torch 由 setup_env.ps1 单独装）
├─ requirements.lock.txt     # pip freeze 的完整可复现版本
├─ setup_env.ps1 / .bat      # 一键创建 venv + 安装依赖 + 自检
├─ check.bat                 # 快捷方式：环境自检
├─ train.bat                 # 快捷方式：训练（带控制台，透传参数）
├─ console.bat               # 桌面快捷方式入口：启动网页控制台
├─ tb.bat                    # 快捷方式：单独启动 TensorBoard
├─ venv/                     # 独立虚拟环境（约 3.3 GB，含 CUDA 版 torch）
├─ runtime/
│  ├─ web_console.py         # 网页控制台（HTTP 服务 + 训练线程）
│  ├─ train.py               # 训练入口（终端模式 / 被网页调用）
│  ├─ check.py               # 环境自检
│  └─ hk_rl/
│     ├─ config.py           # TOML 配置解析
│     ├─ redirect.py         # 把落盘/绘图路径重定向到 wb/（不修改原项目）
│     ├─ ppo.py              # 设备感知的 PPO 训练器（复用上游 GAE 公式）
│     ├─ sim_env.py          # Hornet Protector 模拟器
│     ├─ mock_pipe.py        # 命名管道模拟器（复现 105 字节数据流）
│     ├─ control.py          # 控制台/训练循环共享状态（暂停、保存、胜负、序列）
│     ├─ dashboard.py        # 终端版 rich 仪表盘（备用）
│     ├─ webui.html          # 网页控制台前端
│     ├─ report.py           # 一键报告：图表 + 分析 + 建议
│     └─ tb.py               # TensorBoard 写入与服务管理
├─ setup/
│  ├─ install_prereqs.py     # 安装 BepInEx + mod 到游戏目录
│  ├─ fetch_tools.py         # 重新下载 BepInEx / ViGEmBus
│  └─ create_shortcut.ps1    # 在桌面创建/删除训练控制台快捷方式
├─ tools/                    # BepInEx、ViGEmBus 安装包与 mod DLL
├─ checkpoints/
│  ├─ weights/               # HK_Model.pth / HK_Model_best.pth
│  └─ statistic/             # stats.pkl
├─ assets/                   # performance_graph.png、dashboard_preview.svg 及历史曲线
├─ 报告/                     # 一键生成的 HTML 报告（latest.html 为最近一次）
├─ logs/                     # 运行日志、指标 JSONL、自检报告
└─ runs/
   ├─ tb/<时间戳>/           # TensorBoard event 文件（每次训练一个 run）
   └─ summary_*.json         # 每次运行的汇总
```

---

## 3. 快速开始

### 3.1 安装 mod（本机已完成）

BepInEx 5.4.23.3 与 `DataExtractor.dll` 已安装到游戏目录，`check.py` 显示两项均 PASS。
换机器或需要重装时，先**完全退出游戏**，再执行：

```bat
cd wb
venv\Scripts\python.exe setup\install_prereqs.py
```

如需只看会做什么、不写文件，加 `--dry-run`。脚本重复执行安全；覆盖已有文件加 `--force`。

### 3.2 自检

```bat
check.bat
```

逐项检查 Python、依赖、CUDA、项目文件、特征维度、权重兼容性、游戏、BepInEx、mod、驱动，
并给出每项的修复命令；结果同时写入 `logs/check_report.json`。本机当前结果：**19 项通过，
1 项警告（游戏未运行），0 项失败**。

### 3.3 无游戏自检（网页控制台，已实测通过）

双击桌面 **「Hollow Knight 训练控制台」**（或 `console.bat`），浏览器会打开
<http://127.0.0.1:8000>。**打开页面不会开始训练**：

1. 模式选「模拟自检（无需游戏）」；
2. 可填「单次训练局数」限制本次运行的局数（0 = 不限制）；
3. 勾选确认框，点「确认并开始训练」，浏览器再确认一次。

页面会实时显示 episode、胜率、奖励、损失、熵与四张曲线；跑完后点「一键生成报告」，
HTML 报告写入 `wb/报告/`。

也可以用终端模式跑同样的自检：

```bat
train.bat --mock --max-frames 4000 --update-timestep 512
```

实测 4000 帧 / 4 个 episode / 7 次 PPO 更新，约 63 秒。

### 3.4 真实训练

1. 双击桌面 **「Hollow Knight 训练控制台」**（或 `console.bat`），浏览器打开控制台；
2. 点 **「启动游戏并加载 DataExtractor」**：网页会通过 Steam 拉起游戏，并自动等待
   BepInEx 日志中出现 `Loading [Hollow Knight Data Extractor 1.0.0]`，状态变成
   「游戏已运行 · DataExtractor 已加载 · 数据管道已就绪」；
   （也可以自己手动启动游戏，按钮会识别到“游戏已在运行”）
   冷启动（Steam 未预热）可能需要 1–3 分钟，页面会显示已等待秒数。
3. 在游戏里进入 **Hall of Gods → Hornet Protector → Attuned** 难度；
4. 回到网页：模式选「真实训练」，按需填写「单次训练局数」，勾选确认框，
   点「确认并开始训练」。

> 建议先进入 Hornet Protector 战斗后再开始训练：训练线程会阻塞等待第一帧数据，
> 如果在主菜单就启动，界面会一直显示 0 帧，直到进入战斗才开始推进。

停止方式：网页点「停止训练」，或关闭控制台窗口（Ctrl+C），都会先保存权重、统计与曲线。

### 3.5 常用命令

| 命令 | 作用 |
| --- | --- |
| `check.bat` | 环境自检 |
| `console.bat` | 启动**网页控制台**（桌面快捷方式指向它） |
| `console.bat --port 8010 --no-browser` | 换端口 / 不自动开浏览器 |
| `tb.bat` | 单独启动 TensorBoard |
| `train.bat` | 终端模式训练（备用，无网页） |
| `train.bat --mock --max-frames 4000` | 终端模式无游戏自检 |
| `train.bat --device cuda` | 用 GPU 训练（默认 CPU） |
| `train.bat --fresh` | 忽略旧权重，从头训练 |

网页里的「最大帧数 / 设备 / 更新间隔」只在本次运行生效；默认值仍来自 `config.toml`
的 `[train]`、`[ppo]` 段。

---

## 4. 对上游的修复与设计说明

### 4.1 上游 `main.py` 不会训练（已修复）

`Python/main.py` 里 `is_training = False` 之后**再没有任何地方把它设为 True**，因此
`rollout_buffer.push()` 和 `ppo_trainer.update()` 永远不会执行——原脚本实际上只推理、不训练。
本环境的 `runtime/train.py` 重写了主循环（保持同一套 PPO/GAE 公式），默认开启训练，
并把 `train.enabled` 暴露到配置里。

### 4.2 落盘路径重定向

上游把权重写到 `Checkpoints/`（相对当前工作目录），绘图还写死了一条
`D:\Documentos\Pasta Projetos\...` 的绝对路径，换机器必然失败。
`runtime/hk_rl/redirect.py` 在运行时替换 `FileUtilities` / `NeuralNetUtilities` /
`StatsUtilities` 的静态方法，把文件全部导向 `wb/checkpoints`、`wb/assets`，
pickle 与 checkpoint 格式保持与上游完全一致。

首次运行会把原项目 `Python/Checkpoints` 里的预训练权重与 `stats.pkl`
复制进 `wb/`（仅缺失时复制），因此可以从 5758 个 episode、最佳平均奖励 405.49 的状态继续训练。

### 4.3 输入维度：368 = 4 × 92

`DataHandler.treat_data()` 每帧产出 `15 + bossStateAmount` 个特征。
预训练权重要求每帧 92 维、4 帧堆叠后 368 维，对应 **bossStateAmount = 77**
（Hornet 的 `Control` FSM 状态数）。这个值由游戏版本决定，已写入 `config.toml`。
如果换游戏版本或换 BOSS：

```bat
venv\Scripts\python.exe runtime\check.py      # 会提示维度不匹配
venv\Scripts\python.exe runtime\train.py --fresh
```

### 4.4 运行速度与时间倍速

mod 在 `Start()`/`FixedUpdate()` 里把 `Time.timeScale` 设为 **3**，即游戏以 3 倍速运行，
`FixedUpdate` 约 150 次/秒，所以真实环境下 4096 帧的 PPO 更新间隔约 27 秒。
`--mock` 模拟器默认 240 帧/秒，仅用于验证，不代表真实训练速度。

### 4.5 设备

网络只有 `368 → 256 → 256 → 9`，单帧推理在 CPU 上通常比 GPU 更快（少了 H2D 同步开销），
所以默认 `device = "cpu"`；需要时 `--device cuda` 即可，`PPOTrainer` 会把所有张量放到对应设备。

---

## 5. 产物说明

| 路径 | 内容 |
| --- | --- |
| `checkpoints/weights/HK_Model.pth` | 最新权重 + 优化器状态（覆盖写） |
| `checkpoints/weights/HK_Model_best.pth` | 最近 100 局平均奖励最高时的权重 |
| `checkpoints/statistic/stats.pkl` | episode 数、奖励队列、曲线数据、最佳均值 |
| `assets/performance_graph.png` | 训练曲线（`assets/history/` 保留历史快照） |
| `assets/dashboard_preview.svg` | 控制台界面预览（用浏览器打开） |
| `logs/train_*.log` | 人类可读日志 |
| `logs/train_*.jsonl` | 每个 episode 一条 JSON 指标 |
| `logs/check_report.json` | 自检报告 |
| `runs/tb/<时间戳>/` | TensorBoard event 文件（每次训练一个 run） |
| `报告/report_*.html` | 一键生成的自包含报告（图表内嵌，可打印成 PDF） |
| `报告/latest.html` | 最近一次报告 |
| `runs/summary_*.json` | 每次运行的汇总 |

---

## 6. 网页控制台与报告

### 6.1 启动与「确认后训练」

双击桌面 **「Hollow Knight 训练控制台」**（或 `console.bat`）后：

- 本机启动 HTTP 服务（默认 <http://127.0.0.1:8000>，端口被占用会自动往后找），并打开浏览器；
- 同一时间只允许一个控制台：重复双击会检测到已运行的实例，直接打开已有页面并退出，
  不会在 8000 端口叠加多个服务；
- **页面只是控制台，打开它不会开始训练**；
- 必须两步确认：勾选「我确认游戏已启动…」→ 点「确认并开始训练」→ 浏览器弹窗再确认一次；
- 后端同样校验 `confirm=true`，不带确认的 API 调用会被 400 拒绝。

```toml
[web]
host = "127.0.0.1"
port = 8000
open_browser = true

[report]
output_dir = "报告"
```

### 6.2 页面能看到什么

- **关键指标**：Episode、总胜率、近 100 局胜率、最近奖励、100 局均值、最佳均值、
  最近损失、策略熵、FPS、学习率、设备；
- **实时曲线**：奖励、胜率、损失、策略熵（最近 300 个点）；
- **运行日志**：训练线程的日志实时滚动；
- **报告列表**：历史报告可直接点开。

### 6.3 能控制什么

| 按钮 | 作用 |
| --- | --- |
| 启动游戏并加载 DataExtractor | 通过 Steam 启动游戏，自动等待 BepInEx 加载 DataExtractor 并检测数据管道 |
| 单次训练局数 | 本次运行达到该局数后自动停止并保存（0 = 不限制） |
| 暂停 / 继续 | 暂停时仍推理与操作游戏，只是不更新权重、不记统计，恢复后对局连续 |
| 立即保存 | 保存 `HK_Model.pth`、`stats.pkl` 与 `performance_graph.png` |
| 停止训练 | 先保存再退出训练线程 |
| 学习率 −/＋/应用 | 立即修改优化器学习率并写入 TensorBoard |
| TensorBoard | 启动并打开 <http://127.0.0.1:6006> |
| 一键生成报告 | 生成到 `wb/报告/` 并自动打开 |

### 6.4 TensorBoard

默认开启（`config.toml` 的 `[tensorboard]`），每次训练自动在 `runs/tb/<时间戳>/` 建一个 run，
并自动拉起服务：**http://127.0.0.1:6006**。也可以随时双击 `tb.bat` 单独启动。

| 分组 | 指标 |
| --- | --- |
| `Reward/` | `episode`、`mean100`、`best` |
| `Win/` | `rate`、`rate_100`、`wins` |
| `PPO/` | `loss`、`policy_loss`、`value_loss`、`entropy`、`approx_kl`、`return_mean`、`advantage_mean`、`lr` |
| `Train/` | `frames`、`episodes`、`fps` |
| `Actions/` | 9 个动作（Idle/Up/Down/Left/Right/Jump/Dash/Attack/Cast）的触发频率 |
| `Run/config` | 本次运行的完整配置（Text 面板） |

> 注意：TensorBoard 2.20 依赖 `pkg_resources`，而 `setuptools>=81` 已移除它。
> 本环境已把 `setuptools` 钉在 80.9.0（见 `requirements.txt`），请不要手动升级。
>
> 训练结束后 TensorBoard 进程会保留（方便回看曲线），不需要时在任务管理器结束
> `tensorboard.exe` / `python.exe` 即可；`tb.bat` 前台运行时 Ctrl+C 即可关闭。

### 6.5 一键生成报告

网页里点「一键生成报告」（训练中、结束后都可以点），输出到：

```text
wb/报告/report_<时间戳>.html   # 单文件，图表 base64 内嵌，可离线分享
wb/报告/latest.html            # 最近一次报告
```

报告结构：

1. **关键指标**：本次对局数、胜负/超时、总胜率、近 100 局胜率、100 局平均奖励、
   最佳均值、最近损失、策略熵、帧数、FPS、平均每局帧数；
2. **图表**：奖励与胜率、损失分解（总/策略/价值）、策略熵、动作分布；
3. **最近 20 局明细**：奖励、均值、胜负、滚动胜率、累计帧数；
4. **分析与建议（末尾）**：按数据自动生成结论与下一步建议，覆盖
   - 胜率水平与近期趋势（上升/下滑）；
   - 平均奖励斜率；
   - 损失水平、斜率与波动（判断学习率是否过大、是否退化）；
   - 策略熵（探索是否不足/仍偏随机）；
   - 动作分布（攻击、Idle、冲刺占比是否异常）；
   - 对局长度与样本量（是否频繁死亡、结论是否可信）；
   - 针对以上问题的可执行建议（学习率、batch、熵系数、奖励塑形、训练量等）。

数据来源是本次运行的 `logs/train_*.jsonl` 与 `runs/tb/<run>/`；报告是普通 HTML，
浏览器里「打印 → 另存为 PDF」即可提交。关闭控制台后报告仍在 `wb/报告/`，
直接双击 `latest.html` 也能打开（图表已内嵌，不依赖服务）。

### 6.6 终端模式（备用）

不想用网页时仍可直接运行 `train.bat`（`--no-console` 或重定向输出时退化为普通日志）。
终端模式保留原有热键：

| 热键 | 作用 |
| --- | --- |
| `p` | 暂停 / 继续训练 |
| `s` | 立即保存 |
| `t` | 打开 TensorBoard |
| `+` / `-` | 学习率 ×1.5 / ÷1.5 |
| `q` | 保存并退出 |

界面预览：[assets/dashboard_preview.svg](assets/dashboard_preview.svg)（终端版）。

---

## 7. 常见问题

**网页打不开 / 端口被占用**
`console.bat` 会自动从 8000 往后找空闲端口，控制台窗口里会打印实际地址；也可用
`console.bat --port 8010`。浏览器没自动打开时，手动访问打印出的地址即可。

**点「启动游戏并加载 DataExtractor」失败**
按钮优先用 `steam -applaunch <appid>`，若 90 秒内没出现游戏进程会自动改用
`steam://rungameid/<appid>` 再等 120 秒；冷启动可能需要 1–3 分钟。失败时网页会显示具体阶段
（找不到 steam.exe / 未检测到进程 / 日志里没有 DataExtractor）。Steam AppID 可在
`config.toml` 的 `[game].steam_appid` 修改；手动启动游戏后再点按钮也会被识别为“游戏已在运行”。

**按钮点了没反应 / 页面还是旧界面**
浏览器打开的是旧版页面时按 `Ctrl+F5` 强制刷新（页面右下角会显示控制台版本号）。
如果之前开过多个控制台窗口，请把旧的关掉；新版重复双击只会打开已有实例，不会重复占用端口。

**游戏已在运行，但显示“DataExtractor 未加载”**
查看 `游戏目录\BepInEx\LogOutput.log`，应出现
`Loading [Hollow Knight Data Extractor 1.0.0]`。若没有，检查 `BepInEx\plugins\DataExtractor.dll`
是否存在，以及 BepInEx 是否为 5.4.x（`check.bat` 可验证）。

**设置了「单次训练局数」但没停**
该数值统计的是本次运行完成的局数（胜+负+超时），从 0 开始；如果一局还没结束就不会触发。
0 表示不限制。训练日志会打印「已达到 max_episodes=N，正常停止」。

**在主菜单开始训练，一直显示 0 帧**
训练线程在等待第一帧游戏数据。请先进入 Hall of Gods 的 Hornet Protector 再开始；
此时若点停止，要等下一帧数据到达才会生效（或直接关闭游戏/控制台）。

**网页打不开 / 端口被占用**
`console.bat` 会自动从 8000 往后找空闲端口，控制台窗口里会打印实际地址；也可用
`console.bat --port 8010`。浏览器没自动打开时，手动访问打印出的地址即可。

**打开网页会直接开始训练吗？**
不会。必须在页面里勾选确认并点「确认并开始训练」，后端还会校验 `confirm=true`。

**点了开始一直显示「等待游戏…」**
真实训练模式下需要游戏已启动并进入 Hornet Protector；先用「模拟自检」验证环境是否正常。

**报告里没有图表 / 胜率一直是 0**
至少完成 1 局才有胜负数据；损失和熵来自 TensorBoard，更新次数太少时曲线可能为空。
先训练几十局再生成报告。

**报告的分析与建议是怎么来的？**
基于本次运行的指标做规则化判断：胜率与近期趋势、平均奖励斜率、损失斜率与波动、
策略熵、动作占比、对局长度、样本量等；它给出的是排查方向，不替代人工分析。

**关闭控制台窗口会怎样？**
网页服务和训练线程会一起结束（会先请求保存）。训练中建议用网页的「停止训练」按钮。

**连不上管道 / 一直等待**
确认游戏已启动、BepInEx 已加载 `DataExtractor`、并且人在 Hornet Protector 场景里；
`--wait 60` 可以设置等待上限。

**`load_state_dict` 维度不匹配**
游戏里的 `bossStateAmount` 与 77 不一致（游戏版本或 BOSS 不同）。
用 `--fresh` 从头训练，或把 `config.toml` 的 `[env].boss_state_amount` 改成实际值后重新检查。

**按键没反应**
`check.py` 看 ViGEmBus 是否为 PASS；驱动需要管理员安装并**重启**。
游戏内需处于前台、且没有被 Steam 输入/其他手柄软件抢占。

**pip 安装 vgamepad 卡住**
vgamepad 0.1.0 的 `setup.py` 会自动弹 ViGEmBus 安装程序并阻塞 pip。
本环境用 0.2.0 并设置 `VGAMEPAD_SKIP_VIGEMBUS_INSTALL=true`（`setup_env.ps1` 已处理）。

**想完全恢复原状**
删除 `wb/` 即可（原项目未被修改）；游戏目录用 Steam「验证文件完整性」还原。

---

## 8. 与原项目的关系

- 不改动、不覆盖原项目任何文件；
- 复用其 `Python/Src` 下的模型、数据处理、奖励函数与 PPO 公式；
- 新增的只有 `wb/` 内的环境、脚本、配置与产物；
- 预训练权重来自原项目 `Python/Checkpoints`，首次运行时复制到 `wb/checkpoints`；
- 运行时关闭了字节码写入（`sys.dont_write_bytecode`），不会在原项目 `__pycache__` 里留下 `.pyc`。
