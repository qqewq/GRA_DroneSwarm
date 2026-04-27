import numpy as np
from src.gra_core import GRAEngine

def test_static_foam_zero():
    goal = np.ones(5)
    engine = GRAEngine(goal, 'static')
    state = goal.copy()
    assert engine.foam(state) == 0.0

def test_obnulyator_step():
    goal = np.array([0,0])
    engine = GRAEngine(goal, 'static')
    state = np.array([1,1])
    new_state = engine.obnulyator_step(state, 0.5)
    expected = np.array([0,0])
    np.testing.assert_array_almost_equal(new_state, expected)
