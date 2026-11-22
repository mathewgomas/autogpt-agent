from pricing import apply_discount

def calculate_invoice_total(price: float, discount_pct: float, tax_rate: float) -> float:
    discounted = apply_discount(price, discount_pct)
    # Bug: ignores tax_rate completely
    return round(discounted, 2)
