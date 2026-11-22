def apply_discount(price: float, discount_pct: float) -> float:
    # Bug: subtracts raw percentage instead of proportional discount
    return round(price - discount_pct, 2)
