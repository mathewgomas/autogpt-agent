from rate_table import lookup_tier_surcharge

def compute_tier_total(tier_code: str, base_price: float) -> float:
    return round(base_price + lookup_tier_surcharge(tier_code, base_price), 2)
