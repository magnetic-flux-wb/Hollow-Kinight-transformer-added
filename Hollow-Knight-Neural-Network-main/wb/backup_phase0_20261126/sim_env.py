"""无游戏自检用的 Hornet Protector 模拟器。

产出的 state 字典与 C# DataExtractorMod 写进命名管道的字段完全一一对应，
因此可以直接喂给上游的 DataHandler / NeuralNetUtilities.calculate_reward，
用来验证「状态解析 -> 特征工程 -> PPO -> 落盘」整条链路。

物理是刻意简化的：够用即可，不追求还原游戏手感。
"""
from __future__ import annotations

import math
import random

BOSS_SCENE_HASH = 423158243
HALL_SCENE_HASH = 111111111  # 仅用于 mock：模拟离开 boss 房进入诸神堂
FLOOR_Y = 28.41
ARENA_MIN_X, ARENA_MAX_X = 15.27, 37.74
PLAYER_MAX_HP = 5
PLAYER_MAX_SOUL = 99
ATTACK_DAMAGE = 10
SOUL_PER_HIT = 11
HEAL_SOUL_COST = 33


class HornetSim:
    """极简 2D 战斗模拟器。"""

    def __init__(
        self,
        *,
        seed: int = 0,
        boss_state_amount: int = 77,
        boss_hp: float = 800,
        max_steps: int = 3600,
        dt: float = 1.0 / 60.0,
        hall_after_steps: int = 0,
    ):
        self.rng = random.Random(seed)
        self.boss_state_amount = max(1, int(boss_state_amount))
        self.boss_hp_max = float(boss_hp)
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        # mock 守卫测试：走到第 N 步后把 bossScene 换成“诸神堂”，模拟离开 boss 房
        self.hall_after_steps = int(hall_after_steps)
        self.actions: list[int] = []
        self.episode = 0
        self._pending_reset = False
        self._done = False
        self.reset()

    # ------------------------------------------------------------------ API
    def set_actions(self, actions) -> None:
        """由虚拟手柄回调写入当前帧的动作下标（0..8）。"""
        self.actions = [int(a) for a in actions]

    def reset(self) -> dict:
        self.episode += 1
        self.t = 0
        self._done = False
        self._pending_reset = False
        self.actions = []

        self.px = 22.0 + self.rng.uniform(-2.5, 2.5)
        self.py = FLOOR_Y
        self.pvx = 0.0
        self.pvy = 0.0
        self.hp = PLAYER_MAX_HP
        self.soul = 0
        self.facing_right = True
        self.on_ground = True
        self.jumping = False
        self.dashing = False
        self.invulnerable = False
        self.is_attacking = False

        self._attack_timer = 0.0
        self._attack_cd = 0.0
        self._attack_hit = False
        self._dash_timer = 0.0
        self._dash_cd = 0.0
        self._heal_timer = 0.0
        self._iframes = 0.0

        self.bx = 31.0
        self.by = FLOOR_Y
        self.bvx = 0.0
        self.bvy = 0.0
        self.boss_hp = self.boss_hp_max
        self.boss_state = 0
        self._boss_mode = "idle"
        self._boss_timer = 0.6
        self._boss_dir = -1.0
        return self.state()

    def step(self, actions=None) -> dict:
        """推进一步；返回推进后的 state。"""
        if actions is not None:
            self.set_actions(actions)

        # 死亡/胜利的那一帧先原样返回；下一帧才真正重置，让训练端能看到 done 转换
        if self._pending_reset:
            return self.reset()

        if self._done:
            self._pending_reset = True
            return self.state()

        dt = self.dt
        self.t += 1

        # 计时器
        self._attack_timer = max(0.0, self._attack_timer - dt)
        self._attack_cd = max(0.0, self._attack_cd - dt)
        self._dash_timer = max(0.0, self._dash_timer - dt)
        self._dash_cd = max(0.0, self._dash_cd - dt)
        self._heal_timer = max(0.0, self._heal_timer - dt)
        self._iframes = max(0.0, self._iframes - dt)

        self._update_player(dt)
        self._update_boss(dt)
        self._resolve_combat()

        if self.hp <= 0 or self.boss_hp <= 0:
            self._done = True

        # 超时按失败处理，避免自检时 episode 永不结束
        if self.t >= self.max_steps:
            self.hp = 0
            self._done = True

        return self.state()

    def state(self) -> dict:
        """与 ClientPipe.read_state() 返回的字典结构保持一致。"""
        scene = (
            HALL_SCENE_HASH
            if self.hall_after_steps > 0 and self.t >= self.hall_after_steps
            else BOSS_SCENE_HASH
        )
        return {
            "px": float(self.px),
            "py": float(self.py),
            "pvx": float(self.pvx),
            "pvy": float(self.pvy),
            "hp": int(max(0, self.hp)),
            "maxHp": PLAYER_MAX_HP,
            "soul": int(self.soul),
            "maxSoul": PLAYER_MAX_SOUL,
            "facingRight": bool(self.facing_right),
            "onGround": bool(self.on_ground),
            "jumping": bool(self.jumping),
            "dashing": bool(self.dashing),
            "invulnerable": bool(self.invulnerable),
            "isAttacking": bool(self.is_attacking),
            "bx": float(self.bx),
            "by": float(self.by),
            "bvx": float(self.bvx),
            "bvy": float(self.bvy),
            "bossHp": int(max(0, self.boss_hp)),
            "bossMaxHp": int(self.boss_hp_max),
            "bossState": int(self.boss_state),
            "bossStateAmount": int(self.boss_state_amount),
            "bossScene": scene,
        }

    # ------------------------------------------------------------- internal
    def _update_player(self, dt: float) -> None:
        actions = self.actions
        dash = 6 in actions
        attack = 7 in actions
        heal = 8 in actions
        jump = 5 in actions
        left = 3 in actions
        right = 4 in actions

        moving = 0.0
        if left and not right:
            moving = -8.0
            self.facing_right = False
        elif right and not left:
            moving = 8.0
            self.facing_right = True

        if dash and self._dash_cd <= 0 and self._dash_timer <= 0:
            direction = 1.0 if self.facing_right else -1.0
            self.pvx = 26.0 * direction
            self._dash_timer = 0.12
            self._dash_cd = 0.55

        if self._dash_timer > 0:
            self.dashing = True
        else:
            self.dashing = False
            self.pvx = moving if moving else self.pvx * 0.82

        if jump and self.on_ground:
            self.pvy = 16.0
            self.on_ground = False
            self.jumping = True

        if attack and self._attack_cd <= 0:
            self._attack_timer = 0.18
            self._attack_cd = 0.34
            self._attack_hit = False

        self.is_attacking = self._attack_timer > 0

        if heal and self.soul >= HEAL_SOUL_COST and self._heal_timer <= 0 and self.hp < PLAYER_MAX_HP:
            self.soul -= HEAL_SOUL_COST
            self.hp = min(PLAYER_MAX_HP, self.hp + 1)
            self._heal_timer = 0.9

        # 重力与位移
        if not self.dashing:
            self.pvy -= 48.0 * dt
        self.px = min(ARENA_MAX_X, max(ARENA_MIN_X, self.px + self.pvx * dt))
        self.py += self.pvy * dt

        if self.py <= FLOOR_Y:
            self.py = FLOOR_Y
            self.pvy = 0.0
            self.on_ground = True
            self.jumping = False
        else:
            self.on_ground = False

    def _update_boss(self, dt: float) -> None:
        self._boss_timer -= dt
        dx = self.px - self.bx
        direction = 1.0 if dx > 0 else -1.0
        distance = abs(dx)

        if self._boss_mode == "idle" and self._boss_timer <= 0:
            if distance > 3.2:
                self._boss_mode = "walk"
                self._boss_timer = self.rng.uniform(0.5, 1.1)
            else:
                self._boss_mode = "lunge"
                self._boss_timer = 0.34
                self._boss_dir = direction
        elif self._boss_mode == "walk" and (self._boss_timer <= 0 or distance <= 2.6):
            self._boss_mode = "lunge"
            self._boss_timer = 0.34
            self._boss_dir = direction
        elif self._boss_mode == "lunge" and self._boss_timer <= 0:
            self._boss_mode = "recover"
            self._boss_timer = self.rng.uniform(0.4, 0.8)
        elif self._boss_mode == "recover" and self._boss_timer <= 0:
            self._boss_mode = "idle"
            self._boss_timer = self.rng.uniform(0.3, 0.7)

        if self._boss_mode == "walk":
            self.bvx = 5.5 * direction
        elif self._boss_mode == "lunge":
            self.bvx = 17.0 * self._boss_dir
        else:
            self.bvx *= 0.7

        self.bx = min(ARENA_MAX_X + 2, max(ARENA_MIN_X - 2, self.bx + self.bvx * dt))
        self.bx = min(ARENA_MAX_X, max(ARENA_MIN_X, self.bx))

        # 偶尔跳一下，制造纵向差异
        if self.rng.random() < 0.01 and self.by <= FLOOR_Y + 0.01:
            self.bvy = 15.0
        self.bvy -= 48.0 * dt
        self.by += self.bvy * dt
        if self.by <= FLOOR_Y:
            self.by = FLOOR_Y
            self.bvy = 0.0

        mode_index = {"idle": 0, "walk": 1, "lunge": 2, "recover": 3}
        index = mode_index.get(self._boss_mode, 0)
        self.boss_state = index % self.boss_state_amount

    def _resolve_combat(self) -> None:
        # 玩家挥砍命中 BOSS
        if self._attack_timer > 0 and not self._attack_hit:
            dx = self.bx - self.px
            dy = self.by - self.py
            facing_ok = (dx >= 0) == self.facing_right
            if abs(dy) < 1.9 and abs(dx) < 2.4 and facing_ok:
                self.boss_hp -= ATTACK_DAMAGE
                self.soul = min(PLAYER_MAX_SOUL, self.soul + SOUL_PER_HIT)
                self._attack_hit = True

        # BOSS 冲刺撞击玩家
        if self._boss_mode == "lunge" and self._iframes <= 0:
            if abs(self.bx - self.px) < 1.3 and abs(self.by - self.py) < 1.9:
                self.hp -= 1
                self._iframes = 1.1
                self.invulnerable = self._iframes > 0
                self.pvx = 12.0 * (1.0 if self.px > self.bx else -1.0)
                self.pvy = 6.0

        self.invulnerable = self._iframes > 0
