import numpy as np

MAX_POSITION_X = 37.74
MIN_POSITION_X = 15.27
MAX_POSITION_Y = 40
MIN_POSITION_Y = 28.41
MAX_PLAYER_VELOCITY_X = 20
MAX_PLAYER_VELOCITY_Y = 20.95
MAX_BOSS_VELOCITY_X = 29.37
MAX_BOSS_VELOCITY_Y = 41


class DataHandler:

    @staticmethod
    def stored_size(data: np.ndarray) -> int:

        if data is None:
            return 0

        return data.size

    @staticmethod
    def show(data, index: int = None):
        if index is not None:
            print(f'\r{data[index]}', end="", flush=True)
        else:
            print(f'\r{data}', end="", flush=True)

    @staticmethod
    def treat_data(data: dict) -> np.ndarray:
        """把一帧原始 state 转成固定 92 维特征。

        P1 改动：字段顺序显式写死。原来是遍历 data.items()，靠 dict 的插入顺序
        隐式定义向量顺序——管道一旦增减字段，特征就会静默错位。输出与改动前
        逐位一致：
            [4 维相对位置/速度][2 维玩家速度][3 维资源][6 维布尔][77 维 bossState one-hot]

        P2 起，冷却/计时器等新字段由 wb/runtime/hk_rl/features.py 负责接入，
        这里保持上游语义不变，使 Python/main.py 与旧 checkpoint 仍然可用。
        """
        if not data:
            return np.array([], dtype=float)

        result: list[float] = []

        # --- 相对位置 -------------------------------------------------------
        pos_player = np.array([data.get('px', 0.0), data.get('py', 0.0)])
        pos_boss = np.array([data.get('bx', 0.0), data.get('by', 0.0)])
        pos_delta = pos_boss - pos_player

        range_x = MAX_POSITION_X - MIN_POSITION_X
        range_y = MAX_POSITION_Y - MIN_POSITION_Y

        pos_delta_norm = np.clip(pos_delta / np.array([range_x, range_y]), -1, 1)

        result.append(float(pos_delta_norm[0]))  # deltaX
        result.append(float(pos_delta_norm[1]))  # deltaY

        # --- 相对速度 -------------------------------------------------------
        velocity_player = np.array([data.get('pvx', 0.0), data.get('pvy', 0.0)])
        velocity_boss = np.array([data.get('bvx', 0.0), data.get('bvy', 0.0)])
        velocity_delta = velocity_boss - velocity_player

        result.append(float(velocity_delta[0]) / (MAX_BOSS_VELOCITY_X + MAX_PLAYER_VELOCITY_X))
        result.append(float(velocity_delta[1]) / (MAX_BOSS_VELOCITY_Y + MAX_PLAYER_VELOCITY_Y))

        # --- 玩家速度 -------------------------------------------------------
        result.append(_normalized(data, 'pvx', MAX_PLAYER_VELOCITY_X))
        result.append(_normalized(data, 'pvy', MAX_PLAYER_VELOCITY_Y))

        # --- 资源 -----------------------------------------------------------
        result.append(_ratio(data, 'hp', data.get('maxHp', 1)))
        result.append(_ratio(data, 'soul', data.get('maxSoul', 1)))

        # --- 布尔标志（顺序必须与改动前一致：在 bossHp 之前）----------------
        for key in ('facingRight', 'onGround', 'jumping', 'dashing', 'invulnerable', 'isAttacking'):
            result.append(1.0 if data.get(key) else 0.0)

        # --- Boss 血量 ------------------------------------------------------
        result.append(_ratio(data, 'bossHp', data.get('bossMaxHp', 1)))

        # --- bossState one-hot ----------------------------------------------
        amount = int(data.get('bossStateAmount') or 0)
        one_hot = [0.0] * amount
        boss_state = data.get('bossState')
        if boss_state is not None and 0 <= int(boss_state) < amount:
            one_hot[int(boss_state)] = 1.0
        result.extend(one_hot)

        return np.array(result, dtype=float)


def _normalized(data: dict, key: str, scale: float) -> float:
    """按固定上限归一化；None 沿用上游的 -1.0 空值标志。"""
    value = data.get(key)
    if value is None:
        return -1.0
    return float(value / scale) if scale else 0.0


def _ratio(data: dict, key: str, maximum) -> float:
    """按自身上限归一化；None 沿用上游的 -1.0 空值标志。"""
    value = data.get(key)
    if value is None:
        return -1.0
    try:
        maximum = float(maximum)
    except (TypeError, ValueError):
        maximum = 1.0
    return float(value / maximum) if maximum > 0 else 0.0
