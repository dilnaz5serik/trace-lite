from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

import pandas as pd

REQUIRED_COLUMNS = [
    "transaction_id",
    "timestamp",
    "sender_account",
    "receiver_account",
    "amount",
    "channel",
    "city",
    "sender_account_age_days",
]


class DataError(ValueError):
    """Raised when a CSV cannot be used as a transaction file."""


def load_transactions(source: str | BinaryIO | BytesIO) -> pd.DataFrame:
    try:
        df = pd.read_csv(source)
    except Exception as exc:
        raise DataError("Не удалось прочитать CSV. Проверьте, что это текстовый файл с запятыми.") from exc

    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]

    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        raise DataError("Похоже, в файле разделитель точка с запятой. Сохраните CSV с запятыми.")

    if df.empty:
        raise DataError("Файл пустой: в нём нет транзакций.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataError("Не хватает колонок: " + ", ".join(missing))

    df = df[REQUIRED_COLUMNS].copy()
    for col in ("transaction_id", "sender_account", "receiver_account"):
        if df[col].isna().any() or df[col].astype(str).str.strip().eq("").any():
            raise DataError(f"В колонке {col} есть пустые значения.")
    df["channel"] = df["channel"].fillna("не указан")
    df["city"] = df["city"].fillna("не указан")
    df["transaction_id"] = df["transaction_id"].astype(str).str.strip()
    df["sender_account"] = df["sender_account"].astype(str).str.strip()
    df["receiver_account"] = df["receiver_account"].astype(str).str.strip()
    df["channel"] = df["channel"].astype(str).str.strip()
    df["city"] = df["city"].astype(str).str.strip()

    if df["transaction_id"].eq("").any() or df["transaction_id"].duplicated().any():
        raise DataError("Номера операций пустые или повторяются.")

    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    except (ValueError, TypeError) as exc:
        raise DataError("В колонке timestamp смешаны разные форматы или часовые пояса.") from exc
    if df["timestamp"].isna().any():
        raise DataError("В колонке timestamp есть значения, которые нельзя прочитать как дату и время.")
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        raise DataError("В колонке timestamp смешаны разные форматы или часовые пояса.")
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    if df["amount"].isna().any() or (df["amount"] < 0).any() or df["amount"].isin([float("inf")]).any():
        raise DataError("В колонке amount есть пустые, нечисловые или отрицательные суммы.")

    df["sender_account_age_days"] = pd.to_numeric(df["sender_account_age_days"], errors="coerce")
    ages = df["sender_account_age_days"]
    if ages.isna().any() or (ages < 0).any() or ages.isin([float("inf")]).any():
        raise DataError("В колонке sender_account_age_days есть пустые, нечисловые или отрицательные значения.")

    if (df["sender_account"] == df["receiver_account"]).any():
        raise DataError("В файле есть перевод со счёта на тот же счёт.")

    return df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)


def dataset_summary(df: pd.DataFrame) -> dict:
    accounts = pd.unique(df[["sender_account", "receiver_account"]].to_numpy().ravel())
    return {
        "n_transactions": int(len(df)),
        "n_accounts": int(len(accounts)),
        "total_amount": float(df["amount"].sum()),
        "period_start": df["timestamp"].min(),
        "period_end": df["timestamp"].max(),
    }
