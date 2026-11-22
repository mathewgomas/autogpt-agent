from pricing import apply_discount
from tax import calculate_tax

def calculate_final_bill(price: float, discount_pct: float, tax_rate: float) -> float:
    discounted = apply_discount(price, discount_pct)
    # Bug: subtracts tax instead of adding tax
    return round(discounted - calculate_tax(discounted, tax_rate), 2)
