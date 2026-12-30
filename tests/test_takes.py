from valorant_voice.evaluation.takes import best_take


def test_best_take_is_the_lowest_error_and_the_earliest_on_a_tie():
    assert best_take([0.3, 0.1, 0.2]) == 1
    assert best_take([0.2, 0.0, 0.0]) == 1
    assert best_take([0.0, 0.0, 0.0]) == 0
