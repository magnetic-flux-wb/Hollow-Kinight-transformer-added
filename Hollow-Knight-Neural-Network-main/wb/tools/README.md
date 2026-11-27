# wb/tools —— 训练前置依赖（二进制）

本目录只存放**原样下载的第三方安装包**与从仓库根目录复制过来的 mod DLL，方便离线重装。
它们不是本项目源码，请勿提交到 Git（体积大、且带许可证约束）。

| 文件 | 来源 | 许可证 | 用途 |
| --- | --- | --- | --- |
| `BepInEx_win_x64_5.4.23.3.zip` | https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.3 | LGPL-2.1 | Unity Mono 游戏的 mod 加载器 |
| `ViGEmBus_1.22.0_x64_x86_arm64.exe` | https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0 | BSD-3-Clause | 虚拟 Xbox 360 手柄内核驱动 |
| `mod/DataExtractor.dll` | 本仓库根目录 | 随本项目 | 只向命名管道 `HK_RL_Pipe` 输出游戏状态；**不会自动重开** |
| `mod/DataExtractor_3x_restart.dll` | 本仓库根目录 | 随本项目 | **训练用**：3 倍速 + 目标 boss 房自动重开（1.1.0） |

## 重新下载

```bat
venv\Scripts\python.exe setup\fetch_tools.py
```

## 重新编译训练用 mod

源码在 `C#\DataExtractor\DataExtractor\DataExtractorMod.cs`。修改后运行：

```bat
build_mod.bat
:: 或
venv\Scripts\python.exe setup\build_mod.py
venv\Scripts\python.exe setup\build_mod.py --install   :: 同时装进游戏
```

`build_mod.py` 使用 Visual Studio Build Tools 里的 Roslyn `csc.exe`，输出
`wb\tools\mod\DataExtractor_3x_restart.dll`，并检查产物里是否包含
`HealthManagerDiePatch` / `WaitForSecondsRealtime` 标记。

## 安装

```bat
venv\Scripts\python.exe setup\install_prereqs.py
```

`install_prereqs.py` 会做两件事：把 BepInEx 解压到游戏目录、把
`[game].plugin_build`（默认 `DataExtractor_3x_restart.dll`）复制到
`BepInEx\plugins\DataExtractor.dll`。安装后会检查 DLL 是否含自动重开逻辑，
不含会明确警告。ViGEmBus 驱动需要管理员权限，按脚本提示手动运行安装包即可。

> 注意：`DataExtractor.dll` 是“只发数据”的普通版；训练必须用
> `DataExtractor_3x_restart.dll`，否则胜利后小骑士会留在诸神堂，可能进错 boss 房。
