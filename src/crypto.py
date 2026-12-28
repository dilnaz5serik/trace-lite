from __future__ import annotations

from typing import BinaryIO

import pandas as pd

from .loader import DataError

CRYPTO_COLUMNS = ["wallet_from", "wallet_to", "amount", "timestamp"]


def load_crypto_transfers(source: str | BinaryIO) -> pd.DataFrame:
    try:
        df = pd.read_csv(source)
    except Exception as exc:
        raise DataError("Не удалось прочитать CSV с крипто-переводами.") from exc

    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]
    missing = [col for col in CRYPTO_COLUMNS if col not in df.columns]
    if missing:
        raise DataError("В крипто-файле не хватает колонок: " + ", ".join(missing))
    if df.empty:
        raise DataError("Крипто-файл пустой.")

    df = df[CRYPTO_COLUMNS].copy()
    df["wallet_from"] = df["wallet_from"].astype(str).str.strip()
    df["wallet_to"] = df["wallet_to"].astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["amount"].isna().any() or (df["amount"] < 0).any():
        raise DataError("В крипто-файле есть пустые или нечисловые суммы.")
    if df["timestamp"].isna().any():
        raise DataError("В крипто-файле есть время, которое нельзя прочитать.")
    return df.sort_values("timestamp").reset_index(drop=True)


def find_bank_crypto_links(
    bank_df: pd.DataFrame,
    crypto_df: pd.DataFrame,
    max_hours: float = 4,
    amount_tolerance: float = 0.015,
) -> pd.DataFrame:
    atm = bank_df[(bank_df["channel"] == "atm") & (bank_df["amount"] >= 100_000)].copy()
    links = []
    for bank in atm.itertuples(index=False):
        window = crypto_df[
            (crypto_df["timestamp"] >= bank.timestamp)
            & (crypto_df["timestamp"] <= bank.timestamp + pd.Timedelta(hours=max_hours))
        ]
        for crypto in window.itertuples(index=False):
            if bank.amount <= 0:
                continue
            gap = abs(float(crypto.amount) - float(bank.amount)) / float(bank.amount)
            if gap <= amount_tolerance:
                links.append(
                    {
                        "bank_transaction_id": bank.transaction_id,
                        "bank_account": bank.sender_account,
                        "cash_account": bank.receiver_account,
                        "bank_amount": float(bank.amount),
                        "bank_time": bank.timestamp,
                        "wallet_from": crypto.wallet_from,
                        "wallet_to": crypto.wallet_to,
                        "crypto_amount": float(crypto.amount),
                        "crypto_time": crypto.timestamp,
                        "minutes_after": round((crypto.timestamp - bank.timestamp).total_seconds() / 60, 1),
                        "note": "совпали сумма и близкое время после банкомата; это гипотеза, не доказательство",
                    }
                )
    return pd.DataFrame(links)
