from rate_limiter import TokenBucket

def test_token_bucket_multi_call_refill():
    bucket = TokenBucket(10, 1.0)
    assert bucket.consume(8, now=0.0) is True
    assert bucket.consume(4, now=2.0) is True
    assert bucket.consume(2, now=2.0) is False
