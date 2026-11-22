from checkout import finalize_order

def test_finalize_order_gold():
    assert finalize_order("gold", 200.0) == 215.0

def test_finalize_order_silver():
    assert finalize_order("silver", 100.0) == 112.5
