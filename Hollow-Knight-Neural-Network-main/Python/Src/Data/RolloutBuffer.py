class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.is_terminals = []
        self.log_probs = []
        self.values = []
        # 宏动作空间用：记录每个决策时哪些动作头可选（None 表示不适用）
        self.masks = []

    def push(self, state, action, reward, is_terminal, log_prob, value, mask=None):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.is_terminals.append(is_terminal)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.masks.append(mask)

    def extend(self, other):
        """Phase 0: 把一局 pending buffer 并入 rollout。"""
        self.states.extend(other.states)
        self.actions.extend(other.actions)
        self.rewards.extend(other.rewards)
        self.is_terminals.extend(other.is_terminals)
        self.log_probs.extend(other.log_probs)
        self.values.extend(other.values)
        self.masks.extend(other.masks)

    def __len__(self):
        return len(self.rewards)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.is_terminals.clear()
        self.log_probs.clear()
        self.values.clear()
        self.masks.clear()