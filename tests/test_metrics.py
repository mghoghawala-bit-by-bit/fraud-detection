import pandas as pd
import pytest

from analyze_fraud import (
    load_inputs,
    score_transactions,
    summarize_results,
    unmatched_chargebacks,
)


def make_scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "amount_usd": [100.0, 200.0, 300.0, 400.0],
            "risk_label": ["high", "medium", "low", "low"],
        }
    )


def make_chargebacks(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def row(summary, label):
    return summary.set_index("risk_label").loc[label]


def test_fraud_loss_dollars_by_level():
    summary = summarize_results(make_scored(), make_chargebacks([(1, 90.0), (3, 250.0)]))
    assert row(summary, "high")["fraud_loss_usd"] == 90.0
    assert row(summary, "medium")["fraud_loss_usd"] == 0.0
    assert row(summary, "low")["fraud_loss_usd"] == 250.0


def test_all_levels_shown_in_severity_order_even_when_empty():
    scored = make_scored()
    scored["risk_label"] = "low"
    summary = summarize_results(scored, make_chargebacks([(1, 50.0)]))
    assert list(summary["risk_label"]) == ["high", "medium", "low"]
    assert row(summary, "high")["transactions"] == 0
    assert row(summary, "medium")["transactions"] == 0


def test_empty_level_has_zero_rate_not_error():
    scored = make_scored()
    scored["risk_label"] = "low"
    summary = summarize_results(scored, make_chargebacks([(1, 50.0)]))
    assert row(summary, "high")["chargeback_rate"] == 0
    assert not summary["chargeback_rate"].isna().any()


def test_duplicate_chargeback_records_not_double_counted():
    chargebacks = make_chargebacks([(3, 100.0), (3, 50.0)])
    summary = summarize_results(make_scored(), chargebacks)
    low = row(summary, "low")
    assert low["chargebacks"] == 1
    assert low["transactions"] == 2
    assert low["chargeback_rate"] == 0.5
    assert low["fraud_loss_usd"] == 150.0


def test_fraud_shares_add_up_to_one():
    summary = summarize_results(make_scored(), make_chargebacks([(1, 90.0), (2, 10.0), (3, 100.0)]))
    assert summary["share_of_fraud_cases"].sum() == pytest.approx(1.0)
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)
    assert row(summary, "high")["share_of_fraud_loss"] == pytest.approx(0.45)


def test_no_chargebacks_gives_zero_shares():
    summary = summarize_results(make_scored(), make_chargebacks([]))
    assert (summary["share_of_fraud_cases"] == 0).all()
    assert (summary["share_of_fraud_loss"] == 0).all()


def test_unmatched_chargebacks_are_reported():
    unmatched = unmatched_chargebacks(make_scored(), make_chargebacks([(1, 90.0), (999, 40.0)]))
    assert list(unmatched["transaction_id"]) == [999]


def test_real_data_fraud_loss_matches_chargeback_file():
    accounts, transactions, chargebacks = load_inputs()
    summary = summarize_results(score_transactions(transactions, accounts), chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["transactions"].sum() == len(transactions)
