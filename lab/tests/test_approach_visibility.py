from scripts.debug_approach_visibility import measure


def test_teacher_acquires_brick_before_final_descent():
    result = measure(seed=6100000, task=2)
    assert result['near_visible_fraction'] >= .85
    assert result['longest_pre_close_gap'] <= 10
    assert result['pre_descent_gap'] == 0
    assert result['bilateral_lift'], result['reason']
