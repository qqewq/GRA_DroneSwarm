"""
Обучение дронов: reward за долгоживучесть, тактические игры, коллективная мудрость.
"""
import torch
import numpy as np
from .agents import DroneAgent

class SwarmTrainer:
    """
    Тренер роя с GRA-подкреплением.
    """
    def __init__(self, num_drones=20, state_dim=12, action_dim=5):
        self.drones = [DroneAgent(i, state_dim, action_dim) for i in range(num_drones)]
        self.global_model = DronePolicyNet(state_dim, action_dim)
        self.global_optim = torch.optim.Adam(self.global_model.parameters(), lr=0.0005)

    def mission_reward(self, drone, mission_outcome, gralayer_foam):
        """
        Составная награда:
        - базовое выполнение задачи
        - бонус за выживание (lifetime)
        - штраф за увеличение пены GRA
        """
        survival_bonus = 0.1 * drone.lifetime
        foam_penalty = -0.5 * gralayer_foam
        return mission_outcome + survival_bonus + foam_penalty

    def synchronize_global(self):
        """Перенос опыта всех дронов в глобальную модель (федеративное обучение)."""
        global_weights = self.global_model.state_dict()
        for drone in self.drones:
            local_dict = drone.brain.state_dict()
            for k in global_weights:
                global_weights[k] += local_dict[k] / len(self.drones)
        self.global_model.load_state_dict(global_weights)

    def distribute_global(self):
        """Каждый дрон получает глобальную мудрость."""
        state_dict = self.global_model.state_dict()
        for drone in self.drones:
            drone.brain.load_state_dict(state_dict)

    def train_episode(self, env, max_steps=200):
        """Один эпизод в среде battle_sim."""
        state = env.reset()
        total_reward = 0
        for drone in self.drones:
            drone.lifetime += 1  # живёт ещё один шаг
        for step in range(max_steps):
            actions = [drone.act(state[i])[0] for i, drone in enumerate(self.drones)]
            next_state, rewards, foam_value, done = env.step(actions)
            for i, drone in enumerate(self.drones):
                drone.store_experience(state[i], actions[i], rewards[i], next_state[i])
                drone.update_policy()
            state = next_state
            total_reward += sum(rewards)
            if done:
                break
        self.synchronize_global()
        self.distribute_global()
        return total_reward
