import pandas as pd
import pytest

from recsys.split import to_epoch

T = "2000-12-01"


@pytest.fixture
def toy_ratings():
    """Tiny hand-made log around a cutoff T = 2000-12-01 00:00 UTC.

    user 1: 3 train ratings, 1 test positive on an eligible item, 1 test
            positive on a brand new item (20, never seen before T)
    user 2: 1 train rating, test positive exactly at T (tie -> test)
    user 3: only shows up after T (cold start)
    user 4: train ratings only
    user 5: has a test rating but it's 2 stars (no positive)
    """
    t = to_epoch(T)
    day = 24 * 3600
    rows = [
        (1, 10, 5, t - 5 * day),
        (1, 11, 4, t - 4 * day),
        (1, 12, 2, t - 3 * day),
        (1, 13, 5, t + 1 * day),
        (1, 20, 5, t + 2 * day),
        (2, 10, 4, t - 1),
        (2, 11, 4, t),
        (3, 10, 5, t + day),
        (3, 13, 4, t + day),
        (4, 13, 3, t - 10 * day),
        (4, 12, 4, t - 9 * day),
        (5, 10, 3, t - 2 * day),
        (5, 11, 2, t + 3 * day),
        (1, 11, 5, t + 40 * day),  # outside a 30 day horizon
    ]
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
