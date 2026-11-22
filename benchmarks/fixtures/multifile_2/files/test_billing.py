from pricing import apply_discount
from invoice import calculate_invoice_total

def test_apply_discount():
    assert apply_discount(200.0, 10.0) == 180.0

def test_calculate_invoice_total():
    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0
