宏动作空间改动前的原文件备份。
回滚：把本目录文件按相对路径复制回去，删除 runtime/hk_rl/macro_policy.py、宏 macro_agent.py、config.macro.toml，并删除 checkpoints_macro/ 与 assets_macro/。
默认 config.toml 仍是 arch=mlp，不改任何东西也会走旧路径。
