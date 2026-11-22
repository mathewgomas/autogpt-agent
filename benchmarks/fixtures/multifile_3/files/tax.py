def calculate_tax(amount: float, tax_rate: float) -> float:
    # Bug: multiplies by 100 instead of using decimal tax_rate directly
    return round(amount * tax_rate * 100, 2)
