from __future__ import annotations

import csv
from html import escape
from io import StringIO

import pandas as pd

from src.scoring import HIGH_THRESHOLD, MEDIUM_THRESHOLD


def _money(value: float) -> str:
    return f"{value:,.0f} ₸".replace(",", " ")


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_graph_links(graph, payload: dict) -> bytes:
    scores = dict(zip(payload["accounts"]["account"], payload["accounts"]["risk_score"]))
    roles = payload.get("roles", {})
    chain_edges = {
        (chain["accounts"][i], chain["accounts"][i + 1])
        for chain in payload.get("chains", [])
        for i in range(len(chain["accounts"]) - 1)
    }
    split_edges = {(src, dst) for event in payload.get("splits") or [] for src, dst, _ in event.get("edges", [])}
    rows = [
        {
            "отправитель": src,
            "получатель": dst,
            "сумма": round(float(data.get("amount", 0)), 2),
            "операций": int(data.get("count", 0)),
            "операции": " ".join(data.get("tx_ids", [])),
            "риск отправителя": int(scores.get(src, 0)),
            "риск получателя": int(scores.get(dst, 0)),
            "роль отправителя": roles.get(src, ""),
            "роль получателя": roles.get(dst, ""),
            "цепочка посредников": "да" if (src, dst) in chain_edges else "нет",
            "разбиение и сбор": "да" if (src, dst) in split_edges else "нет",
        }
        for src, dst, data in graph.edges(data=True)
    ]
    links = pd.DataFrame(rows)
    if not links.empty:
        links = links.sort_values(["цепочка посредников", "сумма"], ascending=[True, False])
    return links.to_csv(index=False).encode("utf-8-sig")


def build_summary_report(payload: dict, file_name: str, review_marks: set[str] | None = None) -> bytes:
    summary = payload["summary"]
    tx = payload["transactions"]
    accounts = payload["accounts"]
    total = max(len(tx), 1)
    high = tx[tx["risk_score"] >= HIGH_THRESHOLD]
    mid = tx[(tx["risk_score"] >= MEDIUM_THRESHOLD) & (tx["risk_score"] < HIGH_THRESHOLD)]
    low = tx[tx["risk_score"] < MEDIUM_THRESHOLD]
    high_accounts = accounts[accounts["risk_score"] >= HIGH_THRESHOLD]

    def share(part) -> str:
        return f"{100 * len(part) / total:.1f}%"

    facts = [
        ("Файл", file_name),
        ("Период", f"{summary['period_start']:%d.%m.%Y}–{summary['period_end']:%d.%m.%Y}"),
        ("Транзакций", summary["n_transactions"]),
        ("Счетов", summary["n_accounts"]),
        ("Общая сумма", _money(summary["total_amount"])),
        ("Операций с высоким риском", f"{len(high)} ({share(high)})"),
        ("Сумма операций с высоким риском", _money(float(high["amount"].sum()))),
        ("Счетов с высоким риском", len(high_accounts)),
        ("Цепочек посредников", len(payload.get("chains", []))),
    ]
    facts_html = "".join(
        f'<div class="fact"><span>{escape(label)}</span><strong>{escape(str(value))}</strong></div>'
        for label, value in facts
    )

    sections = [
        f'<div class="facts">{facts_html}</div>',
        "<h2>Распределение риска операций</h2>",
        _table(
            ["Уровень", "Оценка", "Операций", "Доля"],
            [
                ["Низкий", f"0–{MEDIUM_THRESHOLD - 1}", len(low), share(low)],
                ["Средний", f"{MEDIUM_THRESHOLD}–{HIGH_THRESHOLD - 1}", len(mid), share(mid)],
                ["Высокий", f"{HIGH_THRESHOLD}–100", len(high), share(high)],
            ],
        ),
    ]

    stats = sorted((s for s in payload.get("rule_stats") or [] if s["n_tx"]), key=lambda s: -s["n_high"])
    if stats:
        sections += [
            "<h2>Какие признаки сработали</h2>",
            _table(
                ["Признак", "Операций", "Из них высокий риск"],
                [[s["label"], s["n_tx"], s["n_high"]] for s in stats],
            ),
        ]

    chains = payload.get("chains", [])
    sections.append("<h2>Цепочки посредников</h2>")
    if chains:
        items = []
        for chain in chains:
            path = chain["accounts"]
            steps = [f"{path[0]}"]
            for acc, amount in zip(path[1:], chain["amounts"]):
                steps.append(f"({_money(amount)}) → {acc}")
            notes = []
            if path[0] == path[-1]:
                notes.append("круговой возврат")
            if chain["ends_at_atm"]:
                notes.append("конец в банкомате")
            suffix = f" — {', '.join(notes)}" if notes else ""
            items.append(f"<li>{escape(' '.join(steps) + suffix)}</li>")
        sections.append("<ol>" + "".join(items) + "</ol>")
    else:
        sections.append("<p>Цепочки посредников не найдены.</p>")

    splits = payload.get("splits") or []
    if splits:
        sections += [
            "<h2>Разбиение и повторный сбор</h2>",
            _table(
                ["Источник", "Дробитель", "Сборщик", "Операций"],
                [[e["source"], e["hub"], e["collector"], len(set(e["tx_ids"]))] for e in splits],
            ),
        ]

    top_accounts = (high_accounts if not high_accounts.empty else accounts).head(10)
    sections += [
        "<h2>Счета для проверки в первую очередь</h2>",
        _table(
            ["Счёт", "Роль", "Риск", "Причины"],
            [[r.account, r.role, int(r.risk_score), r.reason_text] for r in top_accounts.itertuples()],
        ),
    ]

    top_tx = (high if not high.empty else tx).head(10)
    sections += [
        "<h2>Операции с наибольшим риском</h2>",
        _table(
            ["Операция", "Время", "Перевод", "Сумма", "Риск", "Причины"],
            [
                [
                    r.transaction_id,
                    f"{r.timestamp:%d.%m.%Y %H:%M}",
                    f"{r.sender_account} → {r.receiver_account}",
                    _money(r.amount),
                    int(r.risk_score),
                    r.reason_text,
                ]
                for r in top_tx.itertuples()
            ],
        ),
    ]

    attention = payload.get("attention")
    if attention is not None and not attention.empty:
        sections += [
            "<h2>Крупные переводы для отдельного просмотра</h2>",
            "<p>Оценка ниже порога высокого риска: у этих переводов нет признаков схемы движения денег "
            "(цепочки, транзита, повторного дробления или сбора). Отдельные признаки суммы или времени "
            "могли сработать — они перечислены в причинах.</p>",
            _table(
                ["Операция", "Перевод", "Сумма", "Риск", "Причины"],
                [
                    [
                        r.transaction_id,
                        f"{r.sender_account} → {r.receiver_account}",
                        _money(r.amount),
                        int(r.risk_score),
                        r.reason_text,
                    ]
                    for r in attention.head(10).itertuples()
                ],
            ),
        ]

    if review_marks:
        sections += ["<h2>Отмечено аналитиком для проверки</h2>", f"<p>{escape(', '.join(sorted(review_marks)))}</p>"]

    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>TRACE Lite — краткий отчёт</title>
<style>
body {{ font-family: "Segoe UI", Arial, sans-serif; color: #1c1613; max-width: 980px; margin: 32px auto; padding: 0 20px; line-height: 1.5; }}
h1 {{ margin: 0 0 6px; font-size: 26px; }}
h2 {{ margin: 28px 0 10px; font-size: 18px; border-left: 4px solid #f08a2a; padding-left: 10px; }}
.note {{ color: #5c5048; margin: 0 0 18px; }}
.facts {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.fact {{ border: 1px solid #e2d8cf; border-radius: 10px; padding: 10px 12px; }}
.fact span {{ display: block; color: #6b5e55; font-size: 12px; }}
.fact strong {{ display: block; margin-top: 4px; font-size: 16px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ border: 1px solid #e2d8cf; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #f7f1eb; }}
li {{ margin-bottom: 6px; font-size: 14px; }}
@media print {{ body {{ margin: 0; }} h2 {{ break-after: avoid; }} tr {{ break-inside: avoid; }} }}
</style></head><body>
<h1>TRACE Lite: краткий отчёт по результатам анализа</h1>
<p class="note">Риск-скор — подсказка для аналитика. Решение о проверке принимает человек.</p>
{''.join(sections)}
<h2>Ограничения</h2>
<p>Крупный обычный перевод может выглядеть подозрительно, а аккуратная схема может остаться незамеченной.
Город, канал и возраст счёта сами по себе не дают высокого риска.</p>
</body></html>"""
    return html.encode("utf-8")


def build_summary_csv(payload: dict, file_name: str, review_marks: set[str] | None = None) -> bytes:
    """The same analysis summary as a single CSV table."""
    summary = payload["summary"]
    tx = payload["transactions"]
    accounts = payload["accounts"]
    high = tx[tx["risk_score"] >= HIGH_THRESHOLD]
    rows: list[dict] = []

    def add(section, item, value="", risk="", amount="", details=""):
        rows.append(
            {"раздел": section, "показатель": item, "значение": value, "риск": risk, "сумма": amount, "пояснение": details}
        )

    add("Сводка", "Файл", file_name)
    add("Сводка", "Период", f"{summary['period_start']:%d.%m.%Y}–{summary['period_end']:%d.%m.%Y}")
    add("Сводка", "Транзакций", summary["n_transactions"])
    add("Сводка", "Счетов", summary["n_accounts"])
    add("Сводка", "Общая сумма", amount=round(float(summary["total_amount"]), 2))
    add("Сводка", "Операций с высоким риском", len(high), amount=round(float(high["amount"].sum()), 2))

    for level in ("низкий", "средний", "высокий"):
        part = tx[tx["risk_level"] == level]
        add("Распределение риска", level, len(part), details=f"{100 * len(part) / max(len(tx), 1):.1f}%")

    for stat in payload.get("rule_stats") or []:
        add("Признаки", stat["label"], stat["n_tx"], details=f"из них высокий риск: {stat['n_high']}")

    for i, chain in enumerate(payload.get("chains", []), start=1):
        path = chain["accounts"]
        kind = "круговой возврат" if path[0] == path[-1] else "проход через посредников"
        add(
            "Цепочки",
            f"Цепочка {i}",
            " → ".join(path),
            amount=chain["amounts"][0],
            details=f"{kind}; суммы: {' / '.join(_money(a) for a in chain['amounts'])}; операции: {' '.join(chain['tx_ids'])}",
        )

    for event in payload.get("splits") or []:
        add(
            "Разбиение и сбор",
            event["hub"],
            f"{event['source']} → {event['hub']} → {event['collector']}",
            details="операции: " + " ".join(dict.fromkeys(event["tx_ids"])),
        )

    high_accounts = accounts[accounts["risk_score"] >= HIGH_THRESHOLD]
    for r in (high_accounts if not high_accounts.empty else accounts).head(10).itertuples():
        add("Счета", r.account, r.role, int(r.risk_score), details=r.reason_text)

    for r in (high if not high.empty else tx).head(10).itertuples():
        add("Операции", r.transaction_id, f"{r.sender_account} → {r.receiver_account}", int(r.risk_score), r.amount, r.reason_text)

    attention = payload.get("attention")
    if attention is not None:
        for r in attention.head(10).itertuples():
            add("Крупные переводы", r.transaction_id, f"{r.sender_account} → {r.receiver_account}", int(r.risk_score), r.amount, r.reason_text)

    if review_marks:
        for r in tx[tx["transaction_id"].isin(review_marks)].itertuples():
            add("Отмечено аналитиком", r.transaction_id, f"{r.sender_account} → {r.receiver_account}", int(r.risk_score), r.amount, r.reason_text)

    add("Ограничения", "Назначение", details="Риск-скор — подсказка для аналитика. Решение о проверке принимает человек.")
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def build_account_report(account: str, payload: dict) -> bytes:
    accounts = payload["accounts"]
    tx = payload["transactions"]
    graph = payload["graph"]
    row = accounts[accounts["account"] == account].iloc[0]
    related = tx[(tx["sender_account"] == account) | (tx["receiver_account"] == account)].copy()
    related = related.sort_values(["risk_score", "timestamp"], ascending=[False, True])

    neighbors = []
    if account in graph:
        for src, dst, data in graph.edges(data=True):
            if src == account or dst == account:
                neighbors.append(
                    {
                        "from": src,
                        "to": dst,
                        "amount": data.get("amount", 0),
                        "count": data.get("count", 0),
                        "tx_ids": " ".join(data.get("tx_ids", [])),
                    }
                )

    buffer = StringIO()
    buffer.write("TRACE Lite: отчёт для аналитика\n")
    buffer.write("Это подсказка для проверки, а не решение о блокировке счёта.\n\n")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(
        [
            ("account", account),
            ("risk_score", int(row.risk_score)),
            ("risk_level", row.risk_level),
            ("role", getattr(row, "role", "")),
            ("reasons", row.reason_text),
            ("n_tx", int(row.n_tx)),
        ]
    )
    buffer.write("\n")
    chains = [chain for chain in payload.get("chains", []) if account in chain["accounts"]]
    if chains:
        buffer.write("chains\n")
        for chain in chains:
            writer.writerow(("path", " > ".join(chain["accounts"])))
            writer.writerow(("transactions", " ".join(chain["tx_ids"])))
        buffer.write("\n")
    buffer.write("transactions\n")
    related[
        [
            "transaction_id",
            "timestamp",
            "sender_account",
            "receiver_account",
            "amount",
            "risk_score",
            "risk_level",
            "reason_text",
        ]
    ].to_csv(buffer, index=False)
    buffer.write("\nlinks\n")
    pd.DataFrame(neighbors).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")
