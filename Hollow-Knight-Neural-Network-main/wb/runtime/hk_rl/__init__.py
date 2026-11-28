"""Hollow Knight RL 训练环境的运行时包。

子模块：
    config      配置加载与路径解析
    redirect    把上游项目的保存/绘图路径重定向到 wb/
    ppo         设备感知的 PPO 训练器（复用上游 GAE 公式）
    features    单帧观测 → 特征（显式字段顺序，可选接入冷却/派生量）
    obs         滑动窗口（train / eval / check 共用，避免窗口不一致）
    scene_guard 目标 boss 房/维度守卫
    sim_env     无游戏用的 Hornet Protector 模拟器
    mock_pipe   用命名管道复现 C# mod 的 105 字节数据流
    control     控制台与训练循环共享的控制状态
    dashboard   rich 实时仪表盘 + 键盘热键
    tb          TensorBoard 记录与服务管理
"""

import sys

# 导入原项目的 Python/Src 时不要往原目录写 __pycache__，保证原项目零改动
sys.dont_write_bytecode = True

__all__ = [
    "config",
    "redirect",
    "ppo",
    "features",
    "obs",
    "scene_guard",
    "sim_env",
    "mock_pipe",
    "control",
    "dashboard",
    "tb",
]
