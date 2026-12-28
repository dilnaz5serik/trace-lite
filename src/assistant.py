from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_local_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _account_facts(account: str, payload: dict) -> dict:
    accounts = payload["accounts"]
    tx = payload["transactions"]
    row = accounts[accounts["account"] == account].iloc[0]
    related = tx[(tx["sender_account"] == account) | (tx["receiver_account"] == account)]
    related = related.sort_values("risk_score", ascending=False).head(8)
    chains = [
        " → ".join(chain["accounts"]) + " / " + ", ".join(chain["tx_ids"])
        for chain in payload["chains"]
        if account in chain["accounts"]
    ]
    neighbors = []
    graph = payload["graph"]
    if account in graph:
        neighbors = sorted(set(graph.predecessors(account)) | set(graph.successors(account)))
    return {
        "account": account,
        "risk_score": int(row.risk_score),
        "risk_level": row.risk_level,
        "role": getattr(row, "role", "обычный счёт"),
        "reasons": row.reasons,
        "chains": chains,
        "neighbors": neighbors[:12],
        "transactions": [
            {
                "transaction_id": rec.transaction_id,
                "time": str(rec.timestamp),
                "from": rec.sender_account,
                "to": rec.receiver_account,
                "amount": int(rec.amount),
                "risk_score": int(rec.risk_score),
                "reasons": rec.reasons,
            }
            for rec in related.itertuples(index=False)
        ],
    }


def local_brief(account: str, payload: dict) -> str:
    facts = _account_facts(account, payload)
    lines = [
        f"Черновик без внешней модели. Счёт {facts['account']}: риск {facts['risk_score']} ({facts['risk_level']}).",
        f"Роль: {facts['role']}.",
        "Причины: " + "; ".join(facts["reasons"]) + ".",
    ]
    if facts["chains"]:
        lines.append("Цепочки: " + " | ".join(facts["chains"]) + ".")
    if facts["transactions"]:
        lines.append("Операции для проверки:")
        for item in facts["transactions"][:5]:
            lines.append(
                f"- {item['transaction_id']}: {item['from']} → {item['to']}, "
                f"{item['amount']} ₸, риск {item['risk_score']}; {'; '.join(item['reasons'])}"
            )
    lines.append("Это подсказка аналитику. Решение о проверке принимает человек.")
    return "\n".join(lines)


def explain_account(account: str, payload: dict) -> tuple[str, str]:
    load_local_env()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    facts = _account_facts(account, payload)
    if not api_key:
        return local_brief(account, payload), "local"

    prompt = (
        "Ты помощник банковского аналитика. Напиши короткую справку на русском, 5–8 предложений. "
        "Опирайся только на переданные обезличенные признаки. "
        "Ссылайся на конкретные transaction_id. "
        "Не называй человека виновным и не предлагай блокировать счёт. "
        "В конце напиши, что это черновик для аналитика.\n\n"
        + json.dumps(facts, ensure_ascii=False)
    )
    body = json.dumps(
        {
            "model": "openai/gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Отвечай кратко и только по переданным фактам."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "TRACE Lite",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        if not text:
            raise ValueError("empty")
        return text, "llm"
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, ValueError, TimeoutError):
        return local_brief(account, payload), "local"
