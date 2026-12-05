from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


RISK_ORDER = ["high", "medium", "low"]


def unmatched_chargebacks(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """Chargebacks whose transaction is not in the scored data (their losses are not in the summary)."""
    return chargebacks[~chargebacks["transaction_id"].isin(scored["transaction_id"])]


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    # Every payment must have a known label, or it (and any fraud loss on it) would vanish from the summary.
    unknown = scored.loc[~scored["risk_label"].isin(RISK_ORDER), "transaction_id"]
    if not unknown.empty:
        raise ValueError(
            f"{len(unknown)} transaction(s) have a missing or unknown risk_label: {unknown.tolist()[:10]}"
        )

    # One loss figure per transaction, so duplicate chargeback records are not double-counted.
    losses = chargebacks.groupby("transaction_id", as_index=False)["loss_amount_usd"].sum()

    known_fraud = scored.merge(losses, on="transaction_id", how="left")
    known_fraud["is_chargeback"] = known_fraud["loss_amount_usd"].notna().astype(int)
    known_fraud["loss_amount_usd"] = known_fraud["loss_amount_usd"].fillna(0)

    summary = (
        known_fraud.groupby("risk_label")
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
            chargebacks=("is_chargeback", "sum"),
            fraud_loss_usd=("loss_amount_usd", "sum"),
        )
        # Always show every risk level, in severity order, even when a level is empty.
        .reindex(RISK_ORDER)
        .rename_axis("risk_label")
        .reset_index()
    )
    count_cols = ["transactions", "total_amount_usd", "chargebacks", "fraud_loss_usd"]
    summary[count_cols] = summary[count_cols].fillna(0)
    summary["avg_amount_usd"] = summary["avg_amount_usd"].fillna(0)

    # Share of payments in each level that turned out to be fraud (0 for an empty level).
    summary["chargeback_rate"] = (
        summary["chargebacks"] / summary["transactions"].where(summary["transactions"] > 0)
    ).fillna(0)

    # Share of all known fraud that landed in each level: how much fraud the scoring catches.
    total_cases = summary["chargebacks"].sum()
    total_loss = summary["fraud_loss_usd"].sum()
    summary["share_of_fraud_cases"] = summary["chargebacks"] / total_cases if total_cases else 0.0
    summary["share_of_fraud_loss"] = summary["fraud_loss_usd"] / total_loss if total_loss else 0.0

    summary[["transactions", "chargebacks"]] = summary[["transactions", "chargebacks"]].astype(int)
    return summary


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary\n")
    print(summarize_results(scored, chargebacks).to_string(index=False))

    unmatched = unmatched_chargebacks(scored, chargebacks)
    if not unmatched.empty:
        print(
            f"\nWarning: {len(unmatched)} chargeback(s) worth "
            f"${unmatched['loss_amount_usd'].sum():,.2f} do not match any scored transaction "
            "and are not included in the summary."
        )


if __name__ == "__main__":
    main()
