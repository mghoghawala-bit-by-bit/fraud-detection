import pytest

from risk_rules import label_risk, score_transaction

# A payment with no risk signals at all; each test changes one signal.
BASELINE = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


def score_with(**changes):
    return score_transaction({**BASELINE, **changes})


# --- Risk labels: exact cut-offs ---------------------------------------------------

@pytest.mark.parametrize(
    "score, label",
    [
        (0, "low"),
        (29, "low"),
        (29.9, "low"),
        (30, "medium"),
        (59, "medium"),
        (59.9, "medium"),
        (60, "high"),
        (100, "high"),
    ],
)
def test_label_risk_thresholds(score, label):
    assert label_risk(score) == label


# --- Scores --------------------------------------------------------------------------

def test_baseline_payment_scores_zero():
    assert score_transaction(BASELINE) == 0


def test_score_never_below_0_or_above_100():
    worst_case = {
        "device_risk_score": 99,
        "is_international": 1,
        "amount_usd": 10_000,
        "velocity_24h": 20,
        "failed_logins_24h": 20,
        "prior_chargebacks": 5,
    }
    for tx in [BASELINE, worst_case]:
        assert 0 <= score_transaction(tx) <= 100


@pytest.mark.parametrize("amount, points", [(499.99, 0), (500, 10), (999.99, 10), (1000, 25), (1200, 25)])
def test_large_amount_adds_risk(amount, points):
    assert score_with(amount_usd=amount) == points


@pytest.mark.parametrize("failed_logins, points", [(1, 0), (2, 10), (4, 10), (5, 20)])
def test_failed_logins_add_risk(failed_logins, points):
    assert score_with(failed_logins_24h=failed_logins) == points


# --- Known scoring flaws -----------------------------------------------------------
# These describe how the rules SHOULD behave. They fail today because the rules subtract
# points for these warning signs. strict=True means that once a rule is fixed, its test
# starts passing and pytest reports it, so the xfail marker must then be removed.

KNOWN_FLAW = pytest.mark.xfail(strict=True, reason="Scoring rule is backwards; see risk_rules.py")
RISKY_START = {"amount_usd": 1000}  # starts at 25 points so a subtraction is visible


@KNOWN_FLAW
def test_high_device_risk_adds_risk():
    assert score_with(**RISKY_START, device_risk_score=85) > score_with(**RISKY_START, device_risk_score=45)


@KNOWN_FLAW
def test_international_adds_risk():
    assert score_with(**RISKY_START, is_international=1) > score_with(**RISKY_START)


@KNOWN_FLAW
def test_high_velocity_adds_risk():
    assert score_with(**RISKY_START, velocity_24h=8) > score_with(**RISKY_START, velocity_24h=4)


@KNOWN_FLAW
def test_prior_chargebacks_add_risk():
    assert score_with(**RISKY_START, prior_chargebacks=2) > score_with(**RISKY_START)
