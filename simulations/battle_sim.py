"""
Симулятор боевых столкновений роёв с расчётом GRA-пены.
"""
import numpy as np
from src.swarm import SwarmController

class BattleEnv:
    def __init__(self, config_file='config/hybrid_swarm.yaml'):
        import yaml
        with open(config_file) as f:
            self.config = yaml.safe_load(f)
        self.swarm_a = SwarmController(self.config)
        self.swarm_b = SwarmController(self.config)  # противник
        self.gra_multiverse = self._build_multiverse()

    def _build_multiverse(self):
        # Упрощённо: мультиверс для обеих сторон с общими целями
        pass

    def step(self, actions_a, actions_b):
        # Обновление состояний, вычисление foam
        foam_a = 0.1 * np.random.random()
        foam_b = 0.1 * np.random.random()
        done = foam_a < 0.001  # одна сторона полностью обнулилась
        rewards = [-0.1, -0.1]  # обе стороны стремятся к минимуму пены
        return np.zeros((20,10)), rewards, (foam_a+foam_b)/2, done
