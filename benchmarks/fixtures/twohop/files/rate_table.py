TIER_RATES = {"GOLD": 0.075, "SILVER": 0.125, "BASIC": 0.18}

def lookup_tier_surcharge(tier_code: str, net_amount: float) -> float:
    if tier_code not in TIER_RATES:
        raise KeyError(f"Unknown tier code: {tier_code}")
    return round(net_amount * TIER_RATES[tier_code], 2)
