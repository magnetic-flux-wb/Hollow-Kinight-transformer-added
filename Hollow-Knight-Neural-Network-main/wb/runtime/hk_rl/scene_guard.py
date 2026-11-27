"""场景/维度守卫：确保训练帧来自目标 boss 房。

DataExtractor 在诸神堂（Hall of Gods）里仍会继续发帧，且 boss 字段是上一场的
残留值。训练循环如果只看 bossHp 判断胜负，就可能在诸神堂或别的 boss 房里继续
训练。这里把“当前帧是否属于目标 boss 房”集中成一个可单测的函数。
"""
from __future__ import annotations


def _as_int(value, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def is_target_state(state: dict | None, boss_scene_hash: int, boss_state_amount: int) -> bool:
    """state 是否来自目标 boss 房，且 boss 状态数与配置一致。"""
    if not state:
        return False
    if _as_int(state.get("bossScene")) != int(boss_scene_hash):
        return False
    return _as_int(state.get("bossStateAmount")) == int(boss_state_amount)


def describe_scene(state: dict | None) -> str:
    """给日志用的简短场景描述。"""
    if not state:
        return "state=None"
    return (
        f"bossScene={state.get('bossScene')} "
        f"bossStateAmount={state.get('bossStateAmount')} "
        f"bossHp={state.get('bossHp')} hp={state.get('hp')}"
    )
