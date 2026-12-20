from sanad.limits import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_a_burst_up_to_the_limit_then_waits() -> None:
    clock = Clock()
    limiter = RateLimiter(3, clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [0, 0, 0]
    assert limiter.acquire("a") == 20  # 3 a minute: one every 20 s


def test_the_allowance_refills_over_time() -> None:
    clock = Clock()
    limiter = RateLimiter(60, clock=clock)
    for _ in range(60):
        limiter.acquire("a")
    assert limiter.acquire("a") == 1
    clock.now += 1.0
    assert limiter.acquire("a") == 0
    assert limiter.acquire("a") == 1
    clock.now += 3600
    assert [limiter.acquire("a") for _ in range(60)] == [0] * 60


def test_clients_are_limited_separately() -> None:
    limiter = RateLimiter(1, clock=Clock())
    assert limiter.acquire("a") == 0
    assert limiter.acquire("a") > 0
    assert limiter.acquire("b") == 0


def test_zero_turns_it_off() -> None:
    limiter = RateLimiter(0, clock=Clock())
    assert all(limiter.acquire("a") == 0 for _ in range(1000))


def test_memory_is_bounded_by_evicting_the_least_recent_client() -> None:
    limiter = RateLimiter(1, clock=Clock(), max_clients=2)
    limiter.acquire("a")
    limiter.acquire("b")
    limiter.acquire("a")  # a is now the most recent
    limiter.acquire("c")  # evicts b
    assert limiter.acquire("a") > 0
    assert limiter.acquire("b") == 0  # forgotten, so a fresh allowance
