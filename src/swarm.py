"""
Роевые структуры: пресеты GRA, динамические роли, тактические схемы.
"""
import numpy as np
from .agents import DroneAgent
from .gra_core import GRAEngine

class SwarmController:
    def __init__(self, config: dict):
        """
        config включает тип роя (static/cyclic/chaotic/hybrid) и карту целей GRA.
        """
        self.mode = config['mode']
        self.drones = [DroneAgent(i) for i in range(config.get('num_drones', 10))]
        self.gra_engines = {}
        self._setup_gra_layers(config)

    def _setup_gra_layers(self, config):
        # Уровень 0: каждый дрон — статический обнулятор к своей локальной цели
        for d in self.drones:
            self.gra_engines[f'drone_{d.id}'] = GRAEngine(np.zeros(10), 'static')
        # Уровень 1: циклический GRA для роя (разведка-удар)
        if self.mode in ['cyclic', 'hybrid']:
            self.gra_engines['swarm_cycle'] = GRAEngine(np.zeros(10), 'cyclic')
        # Уровень 2: хаотический GRA для адаптации
        if self.mode in ['chaotic', 'hybrid']:
            self.gra_engines['swarm_chaos'] = GRAEngine(np.zeros(10), 'chaotic')

    def apply_granular_policy(self, drone_id, local_state):
        """Выбор политики с учётом GRA-пены соответствующего уровня."""
        foam = self.gra_engines[f'drone_{drone_id}'].foam(local_state)
        # если пена высока, активируем градиентную коррекцию
        if foam > 0.1:
            local_state = self.gra_engines[f'drone_{drone_id}'].obnulyator_step(local_state, 0.1)
        return local_state
