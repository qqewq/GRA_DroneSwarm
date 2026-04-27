"""
Спортивно-шахматная игра роёв.
Правила, доска, фигуры-рои, визуализация.
"""
import numpy as np
from .swarm import SwarmController

class SwarmChess:
    """
    Объёмные шахматы: рои дронов вместо фигур.
    """
    PIECE_TYPES = ['pawn', 'knight', 'bishop', 'rook', 'queen', 'king']

    def __init__(self, board_size=(8,8,4)):  # трёхмерная доска 8x8x4
        self.board_size = board_size
        self.pieces = {}  # (x,y,z): {'type': ..., 'controller': SwarmController}

    def init_standard_setup(self):
        # Расставляем рои-фигуры по Z-уровням
        # Нижний слой (Z=0) – пешки (рои из 3 дронов)
        for x in range(self.board_size[0]):
            self.pieces[(x, 1, 0)] = self.create_swarm_piece('pawn', 3)
        # Второй слой – фигуры (более крупные рои)
        placement = ['rook','knight','bishop','queen','king','bishop','knight','rook']
        for x, ptype in enumerate(placement):
            self.pieces[(x, 0, 1)] = self.create_swarm_piece(ptype, 5)

    def create_swarm_piece(self, ptype, num_drones):
        config = {'mode': 'hybrid', 'num_drones': num_drones}
        controller = SwarmController(config)
        return {'type': ptype, 'controller': controller}

    def move_piece(self, from_pos, to_pos):
        """Движение как перемещение роя в пространстве."""
        pass

    def visual_board_state(self):
        """Возвращает матрицу для отрисовки в 3D."""
        pass
