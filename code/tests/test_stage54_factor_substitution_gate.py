import numpy as np


def test_item_shuffling_control_uses_absolute_pairing_loss():
    joint = np.array([1.0, 5.0, 9.0])
    single = np.array([1.0, 5.0, 9.0])
    matched_loss = np.abs(joint - single)
    shuffled_loss = np.abs(joint - single[[1, 2, 0]])
    assert matched_loss.mean() == 0.0
    assert (shuffled_loss - matched_loss).mean() > 0.0
