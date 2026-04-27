"""
Запускает шахматную партию роёв как спортивное зрелище.
"""
from src.game import SwarmChess

def main():
    game = SwarmChess(board_size=(8,8,4))
    game.init_standard_setup()
    print("Рои расставлены. Начинаем партию!")
    # Здесь цикл ходов, вызов GRA-обнуления для каждого роя-фигуры
    # Визуализация через matplotlib или web-интерфейс

if __name__ == "__main__":
    main()
