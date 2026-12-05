"""Tests for the fraud summary metrics in analyze_fraud.summarize_results.

The small hand-built example below has every expected number worked out by hand, so each
metric is checked against a known answer rather than against the code's own output.
"""

import pandas as pd
import pytest

from analyze_fraud import (
    RISK_ORDER,
    load_inputs,
    score_transactions,
    summarize_results,
    unmatched_chargebacks,
)

EXPECTED_COLUMNS = [
    "risk_label",
    "transactions",
    "total_amount_usd",
    "avg_amount_usd",
    "chargebacks",
    "fraud_loss_usd",
    "chargeback_rate",
    "share_of_fraud_cases",
    "share_of_fraud_loss",
]


# --- Hand-worked example -----------------------------------------------------------
#
#   id  amount  label    chargeback loss
#    1   100    high     80   (partial loss: loss is less than the payment)
#    2   300    high     -
#    3    50    medium   50
#    4   200    low      -
#    5   400    low      -
#    6   600    low      120  (two chargeback records: 70 + 50)
#
#   level   txns  total  avg     cbs  loss  rate   share_cases  share_loss
#   high    2     400    200.00  1    80    0.50   1/3          80/250  = 0.32
#   medium  1     50     50.00   1    50    1.00   1/3          50/250  = 0.20
#   low     3     1200   400.00  1    120   1/3    1/3          120/250 = 0.48


def make_scored(rows=None):
    rows = rows or [
        (1, 100.0, "high"),
        (2, 300.0, "high"),
        (3, 50.0, "medium"),
        (4, 200.0, "low"),
        (5, 400.0, "low"),
        (6, 600.0, "low"),
    ]
    return pd.DataFrame(rows, columns=["transaction_id", "amount_usd", "risk_label"])


def make_chargebacks(rows=None):
    if rows is None:
        rows = [(1, 80.0), (3, 50.0), (6, 70.0), (6, 50.0)]
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def by_level(summary):
    return summary.set_index("risk_label")


@pytest.fixture
def summary():
    return summarize_results(make_scored(), make_chargebacks())


# --- Shape of the report -------------------------------------------------------------

def test_columns_and_row_order(summary):
    assert list(summary.columns) == EXPECTED_COLUMNS
    assert list(summary["risk_label"]) == RISK_ORDER


def test_count_columns_are_whole_numbers(summary):
    assert pd.api.types.is_integer_dtype(summary["transactions"])
    assert pd.api.types.is_integer_dtype(summary["chargebacks"])


def test_no_missing_values(summary):
    assert not summary.isna().any().any()


# --- Each metric against the hand-worked answer -------------------------------------

@pytest.mark.parametrize(
    "level, transactions, total, avg",
    [("high", 2, 400.0, 200.0), ("medium", 1, 50.0, 50.0), ("low", 3, 1200.0, 400.0)],
)
def test_volume_metrics(summary, level, transactions, total, avg):
    row = by_level(summary).loc[level]
    assert row["transactions"] == transactions
    assert row["total_amount_usd"] == pytest.approx(total)
    assert row["avg_amount_usd"] == pytest.approx(avg)


@pytest.mark.parametrize(
    "level, chargebacks, loss, rate",
    [("high", 1, 80.0, 0.5), ("medium", 1, 50.0, 1.0), ("low", 1, 120.0, 1 / 3)],
)
def test_fraud_metrics(summary, level, chargebacks, loss, rate):
    row = by_level(summary).loc[level]
    assert row["chargebacks"] == chargebacks
    assert row["fraud_loss_usd"] == pytest.approx(loss)
    assert row["chargeback_rate"] == pytest.approx(rate)


@pytest.mark.parametrize(
    "level, share_cases, share_loss",
    [("high", 1 / 3, 0.32), ("medium", 1 / 3, 0.20), ("low", 1 / 3, 0.48)],
)
def test_fraud_capture_shares(summary, level, share_cases, share_loss):
    row = by_level(summary).loc[level]
    assert row["share_of_fraud_cases"] == pytest.approx(share_cases)
    assert row["share_of_fraud_loss"] == pytest.approx(share_loss)


def test_fraud_loss_uses_loss_amount_not_payment_amount(summary):
    # Payment 1 was $100 but only $80 was lost; the report must show the $80.
    assert by_level(summary).loc["high", "fraud_loss_usd"] == pytest.approx(80.0)


# --- Totals reconcile with the inputs -------------------------------------------------

def test_totals_reconcile_with_inputs(summary):
    scored, chargebacks = make_scored(), make_chargebacks()
    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud_cases"].sum() == pytest.approx(1.0)
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)


def test_rates_and_shares_stay_between_0_and_1(summary):
    for col in ["chargeback_rate", "share_of_fraud_cases", "share_of_fraud_loss"]:
        assert summary[col].between(0, 1).all(), col


def test_inputs_are_not_modified():
    scored, chargebacks = make_scored(), make_chargebacks()
    scored_before, chargebacks_before = scored.copy(), chargebacks.copy()
    summarize_results(scored, chargebacks)
    pd.testing.assert_frame_equal(scored, scored_before)
    pd.testing.assert_frame_equal(chargebacks, chargebacks_before)


# --- Edge cases ------------------------------------------------------------------------

def test_duplicate_chargeback_records_count_as_one_case():
    # Payment 6 has two chargeback records; it is one fraud case with $120 total loss.
    row = by_level(summarize_results(make_scored(), make_chargebacks())).loc["low"]
    assert row["chargebacks"] == 1
    assert row["fraud_loss_usd"] == pytest.approx(120.0)


def test_empty_level_shows_zeros_not_errors():
    scored = make_scored([(1, 100.0, "low"), (2, 200.0, "low")])
    summary = summarize_results(scored, make_chargebacks([(1, 100.0)]))
    for level in ["high", "medium"]:
        row = by_level(summary).loc[level]
        assert row["transactions"] == 0
        assert row["total_amount_usd"] == 0
        assert row["avg_amount_usd"] == 0
        assert row["chargeback_rate"] == 0
        assert row["share_of_fraud_loss"] == 0
    assert not summary.isna().any().any()


def test_no_chargebacks_gives_zero_fraud_metrics():
    summary = summarize_results(make_scored(), make_chargebacks([]))
    for col in ["chargebacks", "fraud_loss_usd", "chargeback_rate", "share_of_fraud_cases", "share_of_fraud_loss"]:
        assert (summary[col] == 0).all(), col
    assert summary["transactions"].sum() == 6


def test_unmatched_chargebacks_excluded_from_summary_and_reported():
    chargebacks = make_chargebacks([(1, 80.0), (999, 40.0)])
    summary = summarize_results(make_scored(), chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(80.0)
    assert summary["chargebacks"].sum() == 1

    unmatched = unmatched_chargebacks(make_scored(), chargebacks)
    assert unmatched["transaction_id"].tolist() == [999]
    assert unmatched["loss_amount_usd"].sum() == pytest.approx(40.0)


def test_no_unmatched_chargebacks_returns_empty():
    assert unmatched_chargebacks(make_scored(), make_chargebacks()).empty


@pytest.mark.parametrize("bad_label", [None, "critical", "HIGH"])
def test_missing_or_unknown_label_is_an_error_not_silently_dropped(bad_label):
    scored = make_scored([(1, 100.0, "high"), (2, 300.0, bad_label)])
    with pytest.raises(ValueError, match="risk_label"):
        summarize_results(scored, make_chargebacks([(2, 300.0)]))


# --- Real data: the full pipeline --------------------------------------------------

@pytest.fixture(scope="module")
def real():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return transactions, chargebacks, scored, summarize_results(scored, chargebacks)


def test_real_data_reconciles_with_input_files(real):
    transactions, chargebacks, _, summary = real
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(4854.98)
    assert unmatched_chargebacks(transactions, chargebacks).empty


def test_real_data_chargeback_file_matches_transaction_flag(real):
    # Two independent records of fraud should agree; if not, the loss figures are suspect.
    transactions, chargebacks, _, _ = real
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_real_data_metrics_match_independent_calculation(real):
    # Recompute each level's numbers with plain Python, without the summary code.
    _, chargebacks, scored, summary = real
    loss_by_txn = {}
    for txn, loss in zip(chargebacks["transaction_id"], chargebacks["loss_amount_usd"]):
        loss_by_txn[txn] = loss_by_txn.get(txn, 0.0) + loss

    for level in RISK_ORDER:
        rows = scored[scored["risk_label"] == level]
        fraud_ids = [t for t in rows["transaction_id"] if t in loss_by_txn]
        row = by_level(summary).loc[level]
        assert row["transactions"] == len(rows)
        assert row["total_amount_usd"] == pytest.approx(rows["amount_usd"].sum())
        assert row["chargebacks"] == len(fraud_ids)
        assert row["fraud_loss_usd"] == pytest.approx(sum(loss_by_txn[t] for t in fraud_ids))
