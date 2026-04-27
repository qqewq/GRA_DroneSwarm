"""
Ядро GRA-обнулёнки: пена Φ, проекторы целей, градиентный спуск.
"""
import numpy as np
from scipy.linalg import eigvals

class GRAEngine:
    """
    Движок обнуления для одного уровня/домена.
    Поддерживает вычисление пены и градиентную коррекцию состояния.
    """
    def __init__(self, goal_state: np.ndarray, att_type: str = 'static'):
        """
        goal_state: целевой вектор (для статической) или матрица цикла
        att_type: 'static', 'cyclic', 'chaotic', 'hybrid'
        """
        self.goal = goal_state
        self.type = att_type
        self._precompute_projector()

    def _precompute_projector(self):
        if self.type == 'static':
            # Проектор на подпространство, ортогональное отклонению от цели
            # P = I - 2 * ket(goal)bra(goal) / norm^2 (для нормированного)
            norm = np.linalg.norm(self.goal)
            if norm > 1e-12:
                u = self.goal / norm
                self.P = np.eye(len(self.goal)) - 2 * np.outer(u, u)
            else:
                self.P = np.eye(len(self.goal))
        else:
            # Для циклических/хаотических проектор строится иначе (см. docs/theory.md)
            self.P = np.eye(len(self.goal))  # упрощение

    def foam(self, state: np.ndarray) -> float:
        """
        Пена Φ – сумма квадратов недиагональных элементов в базисе цели.
        Для статической: ||state - goal||^2.
        """
        if self.type == 'static':
            return np.sum((state - self.goal)**2)
        else:
            # Для циклов/хаоса – средняя амплитуда отклонения от аттрактора
            return np.mean((state - self.goal)**2)

    def gradient(self, state: np.ndarray) -> np.ndarray:
        """
        Градиент пены по состоянию.
        """
        if self.type == 'static':
            return 2 * (state - self.goal)
        else:
            return 2 * (state - self.goal)  # упрощённо

    def obnulyator_step(self, state: np.ndarray, lr: float = 0.01) -> np.ndarray:
        """
        Один шаг обнуления: state <- state - lr * grad Φ.
        """
        return state - lr * self.gradient(state)
