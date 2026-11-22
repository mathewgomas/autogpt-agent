from subtotal import compute_tier_total

def finalize_order(tier: str, base_price: float) -> float:
    normalized = tier.strip().lower()
    return compute_tier_total(normalized, base_price)
