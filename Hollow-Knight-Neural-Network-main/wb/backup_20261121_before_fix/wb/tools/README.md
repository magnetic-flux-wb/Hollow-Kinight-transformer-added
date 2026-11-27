# wb/tools —— 训练前置依赖（二进制）

本目录只存放**原样下载的第三方安装包**与从仓库根目录复制过来的 mod DLL，方便离线重装。
它们不是本项目源码，请勿提交到 Git（体积大、且带许可证约束）。

| 文件 | 来源 | 许可证 | 用途 |
| --- | --- | --- | --- |
| `BepInEx_win_x64_5.4.23.3.zip` | https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.3 | LGPL-2.1 | Unity Mono 游戏的 mod 加载器 |
| `ViGEmBus_1.22.0_x64_x86_arm64.exe` | https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0 | BSD-3-Clause | 虚拟 Xbox 360 手柄内核驱动 |
| `mod/DataExtractor.dll` | 本仓库根目录 | 随本项目 | 向命名管道 `HK_RL_Pipe` 输出游戏状态 |
| `mod/DataExtractor_3x_restart.dll` | 本仓库根目录 | 随本项目 | 3 倍速 + 死亡后自动重开的变体 |

## 重新下载

```bat
venv\Scripts\python.exe setup\fetch_tools.py
```

## 安装

```bat
venv\Scripts\python.exe setup\install_prereqs.py
```

`install_prereqs.py` 只做两件事：把 BepInEx 解压到游戏目录、把 `mod/DataExtractor.dll`
复制到 `BepInEx\plugins`。ViGEmBus 驱动需要管理员权限，按脚本提示手动运行安装包即可。

> 注：`DataExtractor_3x_restart.dll` 与 `DataExtractor.dll` 接口相同，二选一改名替换即可。
