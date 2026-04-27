"""
Многоуровневый мультиверс: иерархические GRA-системы.
"""
import numpy as np
from .gra_core import GRAEngine

class MultiVerse:
    """
    K-уровневая структура, где каждый уровень l содержит N_l подсистем.
    Состояние мультиверса: словарь {мультииндекс: вектор}.
    """
    def __init__(self, hierarchy_structure: dict, goal_tree: dict):
        """
        hierarchy_structure: {level: [число подсистем или индексы]}
        goal_tree: дерево целей, ключи как пути '0/1/...'
        """
        self.structure = hierarchy_structure
        self.goal_tree = goal_tree
        self.engines = {}  # GRAEngine для каждого узла
        self._build_engines()

    def _build_engines(self):
        for path, goal in self.goal_tree.items():
            # Определяем тип аттрактора по пути (можно задать в goal)
            att_type = goal.get('type', 'static')
            target = np.array(goal['vector'])
            self.engines[path] = GRAEngine(target, att_type)

    def total_foam(self, state_dict: dict) -> float:
        """Суммарная пена с весами Λ_l (затухание α^l)."""
        alpha = 0.9
        total = 0.0
        for path, s in state_dict.items():
            level = path.count('/')
            weight = alpha ** level
            engine = self.engines[path]
            total += weight * engine.foam(s)
        return total

    def obnulyator_all(self, state_dict: dict, lr: float = 0.01) -> dict:
        """Один шаг обнуления по всем узлам."""
        new_states = {}
        for path, s in state_dict.items():
            engine = self.engines[path]
            new_states[path] = engine.obnulyator_step(s, lr)
        return new_states
