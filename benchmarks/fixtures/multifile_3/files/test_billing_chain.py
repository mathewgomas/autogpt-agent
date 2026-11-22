from pricing import apply_discount
from tax import calculate_tax
from billing import calculate_final_bill

def test_apply_discount():
    assert apply_discount(200.0, 10.0) == 180.0

def test_calculate_tax():
    assert calculate_tax(180.0, 0.05) == 9.0

def test_calculate_final_bill():
    assert calculate_final_bill(200.0, 10.0, 0.05) == 189.0
