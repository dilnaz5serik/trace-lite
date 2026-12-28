from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from .graph_view import find_mule_chains

HIGH_THRESHOLD = 70
MEDIUM_THRESHOLD = 40

# Age, city and channel never create a high score on their own.
WEAK_ONLY_FLAGS = {"night_small", "young_account"}

# Weights are chosen so one weak sign stays below 70.
# A high score needs a scheme: chain, transit, repeat structuring, split-collect or fan-in cash-out.
RULE_WEIGHTS = {
    "unusual_amount": 22,
    "night": 16,
    "night_small": 6,
    "burst": 16,
    "burst_night": 28,
    "structuring": 24,
    "structuring_repeat": 18,
    "large_attention": 26,
    "young_account": 10,
    "transit": 34,
    "young_pass": 18,
    "fan_in": 18,
    "fan_in_collect": 20,
    "fan_in_feed": 24,
    "same_second": 12,
    "peel_chain": 40,
    "round_trip": 40,
    "split_collect": 32,
    "geo_jump": 40,
}

STRONG_FLAGS = {
    "peel_chain",
    "round_trip",
    "transit",
    "structuring_repeat",
    "split_collect",
    "fan_in_collect",
    "fan_in_feed",
    "young_pass",
    "geo_jump",
}

OWN_FLAGS = {"peel_chain", "round_trip", "split_collect", "same_second", "geo_jump"}

# A confirmed scheme gets at least this score, even if the sum of weights is lower.
SCHEME_FLOORS = {
    "peel_chain": 74,
    "round_trip": 74,
    "structuring_repeat": 76,
    "split_collect": 80,
    "fan_in_collect": 80,
    "fan_in_feed": 72,
    "night_burst": 74,
    "geo_jump": 72,
    "geo_jump_online": 50,
    "transit": 72,
}

# A single notable signal is worth a look, so it lands in the medium band.
MEDIUM_FLOORS = {
    "unusual_amount": 40,
    "structuring": 42,
    "large_attention": 44,
    "night": 40,
    "fan_in": 42,
    "same_second": 48,
}

FLOOR_LABELS = {
    "peel_chain": "цепочка посредников",
    "round_trip": "круговой возврат",
    "structuring_repeat": "повторное дробление у порога",
    "split_collect": "разбиение и повторный сбор",
    "fan_in_collect": "вывод денег после сбора",
    "fan_in_feed": "участие в согласованном сборе",
    "night_burst": "ночная серия переводов",
    "geo_jump": "скачок между городами по карте или в банкомате",
    "geo_jump_online": "скачок между городами в онлайн-канале",
    "transit": "быстрый транзит",
    "unusual_amount": "необычная сумма",
    "structuring": "одиночный перевод у порога",
    "large_attention": "крупный перевод",
    "night": "заметная ночная операция",
    "fan_in": "много входящих без схемы",
    "same_second": "переводы в одну секунду без схемы",
}

RULE_LABELS = {
    "unusual_amount": "сумма сильно выше обычной для счёта",
    "night": "ночная операция",
    "burst": "серия переводов за несколько минут",
    "structuring": "сумма чуть ниже круглого порога",
    "structuring_repeat": "повторные переводы чуть ниже порога",
    "large_attention": "крупный перевод для отдельного просмотра",
    "young_account": "молодой счёт и крупная сумма",
    "transit": "деньги почти сразу ушли дальше",
    "young_pass": "новый счёт сразу получил и отправил крупную сумму",
    "fan_in": "много входящих от разных людей",
    "fan_in_collect": "после сбора денег ушла крупная сумма",
    "fan_in_feed": "перевод в согласованный сбор с последующим выводом",
    "same_second": "входящие переводы в одну и ту же секунду",
    "peel_chain": "цепочка посредников с уменьшением суммы",
    "round_trip": "деньги вернулись на исходный счёт",
    "split_collect": "сумма разбита и снова собрана",
    "geo_jump": "операции из разных городов за короткое время",
}

# Thresholds used by the rules. The reasoning for each one is in threshold_notes().
THRESHOLDS = {
    "scheme_amount": 80_000,
    "unusual_ratio": 8,
    "night_hour": 6,
    "night_amount": 20_000,
    "burst_minutes": 15,
    "burst_count": 3,
    "structuring_band": 1_500,
    "structuring_repeat": 3,
    "large_amount": 500_000,
    "young_days": 30,
    "young_amount": 100_000,
    "transit_hours": 1,
    "fan_in_hours": 48,
    "fan_in_senders": 8,
    "fan_in_total": 150_000,
    "cashout_share": 0.7,
    "same_second_count": 8,
    "split_amount": 200_000,
    "split_hours": 2,
    "geo_minutes": 60,
}


def _fmt(value: float) -> str:
    return f"{value:,.0f} ₸".replace(",", " ")


def _pct_above(series: pd.Series, value: float) -> str:
    share = 100 * float((series >= value).mean()) if len(series) else 0
    return f"{share:.1f}%"


def threshold_notes(df: pd.DataFrame) -> list[dict]:
    """Explain every threshold and show how often the loaded file crosses it."""
    t = THRESHOLDS
    amounts = df["amount"]
    median = float(amounts.median())
    ratios = amounts / df["sender_account"].map(_sender_baselines(df)).replace(0, float("nan"))
    night_share = 100 * float((df["timestamp"].dt.hour < t["night_hour"]).mean())
    young_share = 100 * float((df["sender_account_age_days"] <= t["young_days"]).mean())
    band = t["structuring_band"]
    below = int(sum(((amounts >= th - band) & (amounts < th)).sum() for th in (50_000, 100_000)))
    above = int(sum(((amounts >= th) & (amounts < th + band)).sum() for th in (50_000, 100_000)))
    senders = df.groupby("receiver_account")["sender_account"].nunique()
    gaps = df.sort_values("timestamp").groupby("sender_account")["timestamp"].diff().dt.total_seconds() / 60
    quick = 100 * float((gaps.dropna() <= t["burst_minutes"]).mean()) if gaps.notna().any() else 0.0
    seconds = df["timestamp"].dt.second
    top_second = 100 * float(seconds.value_counts(normalize=True).iloc[0])
    big = int((amounts >= t["scheme_amount"]).sum())
    city_share = df.groupby("sender_account")["city"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    stable_cities = 100 * float((city_share >= 0.7).mean())
    rows = [
        (
            "Минимальная сумма схемы",
            _fmt(t["scheme_amount"]),
            "Отсекает бытовые переводы: транзит и цепочки ищутся только среди заметных сумм.",
            f"медиана файла {_fmt(median)}, выше порога {_pct_above(amounts, t['scheme_amount'])} операций",
        ),
        (
            "Необычная сумма",
            f"от {t['unusual_ratio']}× медианы счёта",
            "Обычные колебания расходов редко превышают медиану в несколько раз.",
            f"95% операций ниже {ratios.quantile(0.95):.1f}×, порог превышают {_pct_above(ratios.dropna(), t['unusual_ratio'])}",
        ),
        (
            "Ночь",
            f"00:00–0{t['night_hour']}:00, от {_fmt(t['night_amount'])}",
            "В эти часы обычная активность минимальна; мелкие ночные платежи почти не влияют.",
            f"ночью прошло {night_share:.1f}% операций",
        ),
        (
            "Серия переводов",
            f"от {t['burst_count']} за {t['burst_minutes']} мин",
            "Три перевода подряд за четверть часа — нетипичный темп. Днём признак слабый: так выглядят и выплаты зарплаты.",
            f"{quick:.1f}% повторных переводов счёта идут в пределах {t['burst_minutes']} мин после предыдущего",
        ),
        (
            "Дробление у порога",
            f"до {_fmt(band)} ниже 50 000 или 100 000, от {t['structuring_repeat']} раз",
            "Узкая полоса под круглой суммой; повтор на тот же счёт отличает схему от случайности.",
            f"чуть ниже порогов {below} операций, чуть выше — {above}",
        ),
        (
            "Крупный перевод",
            _fmt(t["large_amount"]),
            "Верхний хвост распределения. Показывается отдельно и сам по себе не даёт высокого риска.",
            f"выше порога {_pct_above(amounts, t['large_amount'])} операций",
        ),
        (
            "Новый счёт",
            f"до {t['young_days']} дн. и от {_fmt(t['young_amount'])}",
            "Первый месяц жизни счёта; возраст учитывается только вместе с крупной суммой.",
            f"операций с новых счетов {young_share:.1f}%",
        ),
        (
            "Транзит",
            f"80–108% суммы за {t['transit_hours']} ч",
            "Почти вся поступившая сумма уходит дальше, пока деньги не успели осесть. Допуск 8% сверху покрывает небольшой остаток на счёте.",
            f"переводов от {_fmt(t['scheme_amount'])}: {big}",
        ),
        (
            "Сбор входящих",
            f"от {t['fan_in_senders']} отправителей и {_fmt(t['fan_in_total'])} за {t['fan_in_hours']} ч",
            "Двое суток — короткое окно для многих независимых отправителей; сумма отсекает мелкие сборы.",
            f"у обычного получателя {senders.median():.0f} отправителя за весь период",
        ),
        (
            "Вывод после сбора",
            f"от {int(t['cashout_share'] * 100)}% собранного за 24 ч",
            "Если следом ушла большая часть собранного, а переводы согласованы по секунде или счёт новый, входящие тоже часть схемы.",
            f"получателей с {t['fan_in_senders']} и более отправителями за весь период: {int((senders >= t['fan_in_senders']).sum())}",
        ),
        (
            "Одна и та же секунда",
            f"от {t['same_second_count']} переводов и 80% входящих",
            "Случайное совпадение секунды у восьми независимых переводов практически невозможно: так выглядит автоматическая отправка.",
            f"самая частая секунда во всём файле встречается в {top_second:.1f}% операций",
        ),
        (
            "Цепочка посредников",
            "от 3 шагов, до 3 ч, 90–99,5% суммы",
            "Посредник оставляет себе небольшую долю и быстро передаёт деньги дальше. Три таких шага подряд редко возникают случайно.",
            f"кандидатов от {_fmt(t['scheme_amount'])}: {big}",
        ),
        (
            "Круговой возврат",
            "3–6 шагов, до 6 ч на шаг, до 24 ч всего",
            "Возврат на исходный счёт сам по себе сильный сигнал, поэтому допуски шире: 85–105% на шаге и не меньше 80% исходной суммы в конце.",
            f"кандидатов от {_fmt(t['scheme_amount'])}: {big}",
        ),
        (
            "Разбиение и сбор",
            f"от {_fmt(t['split_amount'])}, по {t['split_hours']} ч на этап",
            "Крупная сумма расходится по нескольким счетам и снова сходится на одном.",
            f"выше порога {_pct_above(amounts, t['split_amount'])} операций",
        ),
        (
            "Скачок между городами",
            f"до {t['geo_minutes']} мин",
            "За час нельзя переехать между городами. Оценивается смена города, а не сам город, и только при устойчивом домашнем городе.",
            f"устойчивый город есть у {stable_cities:.0f}% отправителей",
        ),
    ]
    return [{"признак": a, "порог": b, "почему": c, "в этом файле": d} for a, b, c, d in rows]


def _soft_cap(raw: float) -> int:
    """Keep low scores as is and compress the top so many signs do not all land on 100."""
    knee = 75
    if raw <= knee:
        return int(raw)
    return int(round(knee + 18 * (1 - math.exp(-(raw - knee) / 45))))


def risk_level(score: int) -> str:
    if score >= HIGH_THRESHOLD:
        return "высокий"
    if score >= MEDIUM_THRESHOLD:
        return "средний"
    return "низкий"


def times_word(value: float) -> str:
    n = max(1, int(round(value)))
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} раз"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} раза"
    return f"{n} раз"


def _add(flags: dict, tx_id: str, name: str, points: int, reason: str) -> None:
    current = flags[tx_id]
    if name in current["names"]:
        return
    current["names"].add(name)
    current["parts"].append((points, reason, name))


def _sender_baselines(df: pd.DataFrame) -> pd.Series:
    return df.groupby("sender_account")["amount"].median()


def _burst_groups(
    df: pd.DataFrame,
    minutes: int = THRESHOLDS["burst_minutes"],
    min_count: int = THRESHOLDS["burst_count"],
) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for sender, g in df.groupby("sender_account"):
        g = g.sort_values("timestamp")
        rows = list(g.itertuples(index=False))
        for i, start in enumerate(rows):
            window = [start]
            for nxt in rows[i + 1 :]:
                if (nxt.timestamp - start.timestamp).total_seconds() <= minutes * 60:
                    window.append(nxt)
                else:
                    break
            if len(window) >= min_count:
                span = (window[-1].timestamp - window[0].timestamp).total_seconds() / 60
                for tx in window:
                    prev = groups.get(tx.transaction_id)
                    if prev is None or len(window) > prev["count"]:
                        groups[tx.transaction_id] = {
                            "count": len(window),
                            "span": max(span, 1),
                            "night": window[0].timestamp.hour < THRESHOLDS["night_hour"],
                        }
    return groups


def _structuring_threshold(amount: float) -> int | None:
    for threshold in (50_000, 100_000):
        if threshold - THRESHOLDS["structuring_band"] <= amount < threshold:
            return threshold
    return None


def _pass_through_events(df: pd.DataFrame) -> list[dict]:
    events = []
    by_sender = {acc: g for acc, g in df.groupby("sender_account")}
    for rec in df.itertuples(index=False):
        outs = by_sender.get(rec.receiver_account)
        if outs is None:
            continue
        window = outs[
            (outs["timestamp"] >= rec.timestamp)
            & (outs["timestamp"] <= rec.timestamp + pd.Timedelta(hours=THRESHOLDS["transit_hours"]))
        ]
        if window.empty:
            continue
        out_sum = float(window["amount"].sum())
        ratio = out_sum / rec.amount if rec.amount else 0
        if rec.amount >= THRESHOLDS["scheme_amount"] and 0.8 <= ratio <= 1.08:
            events.append(
                {
                    "account": rec.receiver_account,
                    "in_id": rec.transaction_id,
                    "out_ids": window["transaction_id"].tolist(),
                    "in_amount": float(rec.amount),
                    "out_amount": out_sum,
                    "minutes": (window["timestamp"].max() - rec.timestamp).total_seconds() / 60,
                    "n_out": int(len(window)),
                }
            )
    return events


def _fan_in_accounts(df: pd.DataFrame) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for receiver, g in df.groupby("receiver_account"):
        g = g.sort_values("timestamp")
        rows = list(g.itertuples(index=False))
        best = None
        for i, start in enumerate(rows):
            window = [start]
            for nxt in rows[i + 1 :]:
                if (nxt.timestamp - start.timestamp) <= pd.Timedelta(hours=THRESHOLDS["fan_in_hours"]):
                    window.append(nxt)
                else:
                    break
            senders = {tx.sender_account for tx in window}
            total = sum(tx.amount for tx in window)
            if len(senders) >= THRESHOLDS["fan_in_senders"] and total >= THRESHOLDS["fan_in_total"]:
                cand = {
                    "n_senders": len(senders),
                    "total": total,
                    "tx_ids": [tx.transaction_id for tx in window],
                }
                if best is None or cand["n_senders"] > best["n_senders"]:
                    best = cand
        if best:
            found[receiver] = best
    return found


def _same_second_deposits(df: pd.DataFrame, min_count: int = THRESHOLDS["same_second_count"]) -> dict[str, dict]:
    """Own sign: many incoming transfers land on the same second of the minute."""
    found: dict[str, dict] = {}
    stamped = df.assign(second=df["timestamp"].dt.second)
    # Files with minute precision have the same second everywhere.
    if (stamped["second"] == 0).mean() > 0.9:
        return found
    for receiver, g in stamped.groupby("receiver_account"):
        if len(g) < min_count:
            continue
        counts = g["second"].value_counts()
        top_second = int(counts.index[0])
        top_count = int(counts.iloc[0])
        if top_count < min_count or top_count / len(g) < 0.8:
            continue
        matched = g[g["second"] == top_second]
        found[receiver] = {
            "second": top_second,
            "n": top_count,
            "n_senders": int(matched["sender_account"].nunique()),
            "tx_ids": matched["transaction_id"].tolist(),
        }
    return found


def _geo_jumps(df: pd.DataFrame, minutes: int = THRESHOLDS["geo_minutes"]) -> list[dict]:
    """Own sign: an operation from a foreign city right after one from the home city."""
    found: list[dict] = []
    groups = [(sender, g) for sender, g in df.groupby("sender_account") if len(g) >= 3]
    if not groups:
        return found
    stable = sum(g["city"].value_counts(normalize=True).iloc[0] >= 0.7 for _, g in groups)
    # If cities are scattered across the whole file, a city change says nothing.
    if stable / len(groups) < 0.8:
        return found
    for sender, g in groups:
        counts = g["city"].value_counts()
        if len(counts) < 2 or counts.iloc[0] / len(g) < 0.7:
            continue
        home = counts.index[0]
        rows = list(g.sort_values("timestamp").itertuples(index=False))
        for prev, cur in zip(rows, rows[1:]):
            gap = (cur.timestamp - prev.timestamp).total_seconds() / 60
            if prev.city == home and cur.city != home and gap <= minutes:
                found.append(
                    {
                        "tx_id": cur.transaction_id,
                        "prev_id": prev.transaction_id,
                        "account": sender,
                        "home": home,
                        "city": cur.city,
                        "minutes": gap,
                        "channel": str(cur.channel).lower(),
                        "physical": str(cur.channel).lower() in {"card", "atm"},
                        "home_count": int(counts.iloc[0]),
                        "total_count": int(len(g)),
                    }
                )
    return found


def _split_collect(df: pd.DataFrame) -> list[dict]:
    events = []
    for rec in df.itertuples(index=False):
        if rec.amount < THRESHOLDS["split_amount"]:
            continue
        hub = rec.receiver_account
        outs = df[
            (df["sender_account"] == hub)
            & (df["timestamp"] >= rec.timestamp)
            & (df["timestamp"] <= rec.timestamp + pd.Timedelta(hours=THRESHOLDS["split_hours"]))
        ]
        if len(outs) < 2:
            continue
        collectors: dict[str, list[str]] = defaultdict(list)
        follow_ids = []
        for out in outs.itertuples(index=False):
            follow_ids.append(out.transaction_id)
            nxt = df[
                (df["sender_account"] == out.receiver_account)
                & (df["timestamp"] >= out.timestamp)
                & (df["timestamp"] <= out.timestamp + pd.Timedelta(hours=THRESHOLDS["split_hours"]))
            ]
            for hop in nxt.itertuples(index=False):
                collectors[hop.receiver_account].append(hop.transaction_id)
                follow_ids.append(hop.transaction_id)
        for collector, ids in collectors.items():
            if len(ids) >= 2:
                gathered = df[df["transaction_id"].isin(ids)]
                middles = list(dict.fromkeys(gathered["sender_account"]))
                parts_out = outs[outs["receiver_account"].isin(middles)]
                scheme_rows = pd.concat([parts_out, gathered])
                events.append(
                    {
                        "in_id": rec.transaction_id,
                        "source": rec.sender_account,
                        "hub": hub,
                        "collector": collector,
                        "tx_ids": [rec.transaction_id, *follow_ids],
                        "middles": middles,
                        "in_amount": float(rec.amount),
                        "out_amount": float(gathered["amount"].sum()),
                        "start": rec.timestamp,
                        "end": gathered["timestamp"].max(),
                        "edges": [
                            (rec.sender_account, hub, float(rec.amount)),
                            *[
                                (row.sender_account, row.receiver_account, float(row.amount))
                                for row in scheme_rows.itertuples(index=False)
                            ],
                        ],
                    }
                )
    return events


def _account_roles(
    accounts: list[str],
    chains: list[dict],
    splits: list[dict],
    fan_in: dict[str, dict],
    pass_events: list[dict],
    tx_scores: pd.DataFrame | None = None,
) -> dict[str, str]:
    roles = {acc: "обычный счёт" for acc in accounts}
    if tx_scores is not None:
        high = tx_scores[tx_scores["risk_score"] >= HIGH_THRESHOLD]
        for rec in high.itertuples(index=False):
            names = set(rec.flag_names)
            if "fan_in_feed" in names:
                roles[rec.sender_account] = "участник сбора"
            if "fan_in_collect" in names:
                roles[rec.receiver_account] = "получатель собранных денег"
            if "night" in names and "burst" in names:
                roles[rec.sender_account] = "отправитель ночной серии"
            if "structuring_repeat" in names:
                roles[rec.sender_account] = "отправитель дробления"
                roles[rec.receiver_account] = "получатель дробления"
            if "geo_jump" in names:
                roles[rec.sender_account] = "счёт со скачком между городами"
    for event in pass_events:
        roles[event["account"]] = "транзитный счёт"
    for acc in fan_in:
        roles[acc] = "сборщик входящих"
    for event in splits:
        for mid in event.get("middles", []):
            roles[mid] = "посредник разбиения"
        roles[event["source"]] = "источник разбиения"
        roles[event["hub"]] = "дробитель суммы"
        roles[event["collector"]] = "сборщик"
    for chain in chains:
        path = chain["accounts"]
        if path[0] == path[-1]:
            roles[path[0]] = "счёт кругового возврата"
        else:
            roles[path[0]] = "источник цепочки"
            roles[path[-1]] = "вывод в банкомат" if chain["ends_at_atm"] else "конец цепочки"
        for mid in path[1:-1]:
            roles[mid] = "посредник"
    return roles


def _rule_stats(tx_scores: pd.DataFrame) -> list[dict]:
    rows = []
    for name, label in RULE_LABELS.items():
        mask = pd.Series(
            [name in names for names in tx_scores["flag_names"]], index=tx_scores.index, dtype=bool
        )
        hit = tx_scores[mask]
        if hit.empty:
            continue
        high_hit = hit[hit["risk_score"] >= HIGH_THRESHOLD]
        rows.append(
            {
                "rule": name,
                "label": label,
                "own": name in OWN_FLAGS,
                "n_tx": int(len(hit)),
                "n_high": int(len(high_hit)),
                "examples": high_hit["transaction_id"].head(4).tolist()
                or hit["transaction_id"].head(4).tolist(),
            }
        )
    rows.sort(key=lambda item: (-item["n_high"], -item["n_tx"]))
    return rows


def analyze(df: pd.DataFrame) -> dict:
    flags: dict[str, dict] = {
        tx_id: {"names": set(), "parts": []} for tx_id in df["transaction_id"]
    }
    baselines = _sender_baselines(df)
    bursts = _burst_groups(df)
    pass_events = _pass_through_events(df)
    fan_in = _fan_in_accounts(df)
    same_second = _same_second_deposits(df)
    chains = find_mule_chains(df, min_amount=THRESHOLDS["scheme_amount"])
    geo_jumps = _geo_jumps(df)
    splits = _split_collect(df)

    chain_tx_ids = {tx_id for chain in chains for tx_id in chain["tx_ids"]}
    structuring_pairs: dict[tuple[str, str], list[str]] = defaultdict(list)

    for rec in df.itertuples(index=False):
        tx_id = rec.transaction_id
        median = float(baselines.get(rec.sender_account, rec.amount) or rec.amount)
        ratio = rec.amount / median if median else 1
        hour = rec.timestamp.hour

        if ratio >= THRESHOLDS["unusual_ratio"] and rec.amount >= THRESHOLDS["scheme_amount"]:
            _add(
                flags,
                tx_id,
                "unusual_amount",
                RULE_WEIGHTS["unusual_amount"],
                f"сумма в {times_word(ratio)} выше обычной для счёта",
            )

        if hour < THRESHOLDS["night_hour"]:
            if rec.amount >= THRESHOLDS["night_amount"]:
                _add(flags, tx_id, "night", RULE_WEIGHTS["night"], f"перевод в {rec.timestamp:%H:%M} ночи")
            else:
                _add(
                    flags,
                    tx_id,
                    "night_small",
                    RULE_WEIGHTS["night_small"],
                    f"перевод в {rec.timestamp:%H:%M} ночи",
                )

        if tx_id in bursts:
            info = bursts[tx_id]
            points = RULE_WEIGHTS["burst_night"] if info["night"] else RULE_WEIGHTS["burst"]
            _add(
                flags,
                tx_id,
                "burst",
                points,
                f"серия из {info['count']} переводов за {info['span']:.0f} мин",
            )

        threshold = _structuring_threshold(float(rec.amount))
        if threshold:
            structuring_pairs[(rec.sender_account, rec.receiver_account)].append(tx_id)
            _add(
                flags,
                tx_id,
                "structuring",
                RULE_WEIGHTS["structuring"],
                f"сумма {_fmt(rec.amount)} чуть ниже порога {_fmt(threshold)}",
            )

        if rec.amount >= THRESHOLDS["large_amount"]:
            _add(
                flags,
                tx_id,
                "large_attention",
                RULE_WEIGHTS["large_attention"],
                f"крупный перевод на {int(rec.amount):,} ₸".replace(",", " "),
            )

        if rec.sender_account_age_days <= THRESHOLDS["young_days"] and rec.amount >= THRESHOLDS["young_amount"]:
            _add(
                flags,
                tx_id,
                "young_account",
                RULE_WEIGHTS["young_account"],
                f"счёт отправителя существует {int(rec.sender_account_age_days)} дн.",
            )

    for (sender, receiver), ids in structuring_pairs.items():
        if len(ids) >= THRESHOLDS["structuring_repeat"]:
            for tx_id in ids:
                _add(
                    flags,
                    tx_id,
                    "structuring_repeat",
                    RULE_WEIGHTS["structuring_repeat"],
                    f"{len(ids)} повторных переводов чуть ниже порога со счёта {sender} на {receiver}",
                )

    for event in pass_events:
        minutes = max(event["minutes"], 1)
        in_reason = (
            f"получатель {event['account']} почти сразу переслал деньги дальше за {minutes:.0f} мин"
        )
        out_reason = (
            f"счёт {event['account']} почти сразу переслал полученные деньги дальше за {minutes:.0f} мин"
        )
        _add(flags, event["in_id"], "transit", RULE_WEIGHTS["transit"], in_reason)
        for tx_id in event["out_ids"]:
            _add(flags, tx_id, "transit", RULE_WEIGHTS["transit"], out_reason)

        sender_age = df.loc[df["transaction_id"] == event["out_ids"][0], "sender_account_age_days"]
        if (
            not sender_age.empty
            and float(sender_age.iloc[0]) <= THRESHOLDS["young_days"]
            and event["in_amount"] >= THRESHOLDS["young_amount"]
        ):
            combo = "новый счёт сразу получил крупную сумму и отправил её дальше"
            _add(flags, event["in_id"], "young_pass", RULE_WEIGHTS["young_pass"], combo)
            for tx_id in event["out_ids"]:
                _add(flags, tx_id, "young_pass", RULE_WEIGHTS["young_pass"], combo)

    for receiver, info in fan_in.items():
        reason = f"на счёт {receiver} за короткое время пришли переводы от {info['n_senders']} разных людей"
        for tx_id in info["tx_ids"]:
            _add(flags, tx_id, "fan_in", RULE_WEIGHTS["fan_in"], reason)
        last_in = df.loc[df["transaction_id"].isin(info["tx_ids"]), "timestamp"].max()
        later_out = df[
            (df["sender_account"] == receiver)
            & (df["amount"] >= 100_000)
            & (df["timestamp"] >= last_in)
            & (df["timestamp"] <= last_in + pd.Timedelta(hours=24))
        ]
        for tx_id in later_out["transaction_id"]:
            _add(flags, tx_id, "fan_in", RULE_WEIGHTS["fan_in"], reason)
            _add(
                flags,
                tx_id,
                "fan_in_collect",
                RULE_WEIGHTS["fan_in_collect"] + 2,
                f"после сбора денег счёт {receiver} отправил крупную сумму дальше",
            )
        if not later_out.empty:
            out_sum = float(later_out["amount"].sum())
            young = float(later_out["sender_account_age_days"].min()) <= THRESHOLDS["young_days"]
            coordinated = receiver in same_second
            if out_sum >= THRESHOLDS["cashout_share"] * info["total"] and (coordinated or young):
                feed_reason = (
                    f"перевод вошёл в сбор на {receiver}: после него счёт вывел {_fmt(out_sum)} дальше"
                )
                for tx_id in info["tx_ids"]:
                    _add(flags, tx_id, "fan_in_feed", RULE_WEIGHTS["fan_in_feed"], feed_reason)

    for receiver, info in same_second.items():
        reason = (
            f"{info['n']} входящих переводов на {receiver} прошли в одну и ту же секунду "
            f":{info['second']:02d}"
        )
        for tx_id in info["tx_ids"]:
            _add(flags, tx_id, "same_second", RULE_WEIGHTS["same_second"], reason)
        collect_ids = df.loc[
            (df["sender_account"] == receiver) & (df["amount"] >= 100_000),
            "transaction_id",
        ]
        for tx_id in collect_ids:
            _add(flags, tx_id, "same_second", RULE_WEIGHTS["same_second"], reason)

    for chain in chains:
        circular = chain["accounts"][0] == chain["accounts"][-1]
        if circular:
            hours = f"{(chain['end'] - chain['start']).total_seconds() / 3600:.1f}".replace(".", ",")
            reason = (
                f"деньги вернулись на счёт {chain['accounts'][0]} через посредников за {hours} ч: "
                f"ушло {_fmt(chain['amounts'][0])}, вернулось {_fmt(chain['amounts'][-1])}"
            )
            flag_name = "round_trip"
        else:
            reason = (
                f"перевод входит в цепочку посредников из {len(chain['accounts'])} счетов: "
                "сумма на каждом шаге чуть уменьшается"
            )
            flag_name = "peel_chain"
        for tx_id in chain["tx_ids"]:
            _add(flags, tx_id, flag_name, RULE_WEIGHTS[flag_name], reason)

    for event in splits:
        reason = (
            f"крупная сумма разбита через {event['hub']} и снова собрана на счёте {event['collector']}"
        )
        for tx_id in event["tx_ids"]:
            _add(flags, tx_id, "split_collect", RULE_WEIGHTS["split_collect"], reason)

    physical_jumps = set()
    geo_context: dict[str, str] = {}
    channel_words = {"card": "операция картой", "atm": "операция в банкомате"}
    for jump in geo_jumps:
        how = channel_words.get(jump["channel"], f"онлайн-операция ({jump['channel']})")
        _add(
            flags,
            jump["tx_id"],
            "geo_jump",
            RULE_WEIGHTS["geo_jump"],
            f"скачок между городами: {how} в городе {jump['city']} через {max(jump['minutes'], 1):.0f} мин после "
            f"операции {jump['prev_id']} в городе {jump['home']}",
        )
        context = (
            f"обычно счёт работает в городе {jump['home']}: там {jump['home_count']} из "
            f"{jump['total_count']} его операций"
        )
        if jump["physical"]:
            context += ", а для карты или банкомата нужно быть на месте"
        geo_context[jump["tx_id"]] = context
        if jump["physical"]:
            physical_jumps.add(jump["tx_id"])

    tx_rows = []
    for rec in df.itertuples(index=False):
        parts = sorted(flags[rec.transaction_id]["parts"], key=lambda x: -x[0])
        raw = sum(p[0] for p in parts)
        names = flags[rec.transaction_id]["names"]
        strong = names & STRONG_FLAGS
        if rec.transaction_id not in physical_jumps:
            strong.discard("geo_jump")
        score = _soft_cap(raw)
        if score >= HIGH_THRESHOLD and not strong:
            score = 69
        if names and names <= WEAK_ONLY_FLAGS:
            score = min(score, 39)
        for name in ("peel_chain", "round_trip", "structuring_repeat", "split_collect", "fan_in_collect", "fan_in_feed"):
            if name in names:
                score = max(score, SCHEME_FLOORS[name])
        if "night" in names and "burst" in names and rec.amount >= THRESHOLDS["night_amount"]:
            score = max(score, SCHEME_FLOORS["night_burst"])
        if "geo_jump" in names:
            key = "geo_jump" if rec.transaction_id in physical_jumps else "geo_jump_online"
            score = max(score, SCHEME_FLOORS[key])
        if "transit" in names and rec.amount >= THRESHOLDS["scheme_amount"]:
            score = max(score, SCHEME_FLOORS["transit"])
        scheme = bool(strong) or ("night" in names and "burst" in names)
        size = min(1.0, math.log10(max(rec.amount, 10_000) / 10_000) / 2)
        if not scheme:
            floors = [floor for name, floor in MEDIUM_FLOORS.items() if name in names]
            if floors:
                score = min(max(score, max(floors) + round(8 * size)), 69)
        if score >= HIGH_THRESHOLD:
            # Break ties inside one scheme: more accumulated evidence and a larger amount go first.
            evidence = min(raw, 80) / 80
            score += 3 * evidence + 4 * size
        score = min(100, score)
        reasons = [p[1] for p in parts[:3]]
        if rec.transaction_id in geo_context:
            at = next(i for i, p in enumerate(parts) if p[2] == "geo_jump")
            reasons = [p[1] for p in parts]
            reasons.insert(at + 1, geo_context[rec.transaction_id])
            reasons = reasons[:3]
        if not reasons:
            reasons = ["обычная операция без заметных признаков риска"]
        tx_rows.append(
            {
                "transaction_id": rec.transaction_id,
                "timestamp": rec.timestamp,
                "sender_account": rec.sender_account,
                "receiver_account": rec.receiver_account,
                "amount": rec.amount,
                "channel": rec.channel,
                "city": rec.city,
                "sender_account_age_days": rec.sender_account_age_days,
                "risk_score": score,
                "risk_level": risk_level(score),
                "reasons": reasons,
                "reason_text": "; ".join(reasons),
                "flag_names": sorted(names),
                "flag_reasons": [(p[2], p[1]) for p in parts],
                "needs_attention": bool(rec.amount >= THRESHOLDS["large_amount"] and score < HIGH_THRESHOLD),
            }
        )

    tx_scores = pd.DataFrame(tx_rows)
    high_mask = tx_scores["risk_score"] >= HIGH_THRESHOLD
    if high_mask.sum() > 1:
        # Operations that share a score are spread by amount so the queue has a clear order.
        grouped = tx_scores[high_mask].groupby(tx_scores.loc[high_mask, "risk_score"].round())
        spread = grouped["amount"].rank(pct=True, method="first")
        tx_scores.loc[high_mask, "risk_score"] += 3 * (spread - 0.5)
    tx_scores["risk_score"] = tx_scores["risk_score"].round().clip(0, 100).astype(int)
    tx_scores.loc[high_mask, "risk_score"] = tx_scores.loc[high_mask, "risk_score"].clip(lower=HIGH_THRESHOLD)
    tx_scores["risk_level"] = tx_scores["risk_score"].map(risk_level)
    tx_scores = tx_scores.sort_values(
        ["risk_score", "amount"], ascending=[False, False]
    ).reset_index(drop=True)

    transit_accounts = {event["account"] for event in pass_events}
    structuring_receivers = {
        receiver for (sender, receiver), ids in structuring_pairs.items() if len(ids) >= THRESHOLDS["structuring_repeat"]
    }
    chain_accounts = {acc for chain in chains for acc in chain["accounts"]}
    split_accounts = {event["hub"] for event in splits} | {event["collector"] for event in splits}
    accounts = sorted(pd.unique(df[["sender_account", "receiver_account"]].to_numpy().ravel()))
    roles = _account_roles(accounts, chains, splits, fan_in, pass_events, tx_scores)

    time_by_id = dict(zip(df["transaction_id"], df["timestamp"]))
    account_rows = []
    for acc in accounts:
        related = tx_scores[
            (tx_scores["sender_account"] == acc) | (tx_scores["receiver_account"] == acc)
        ]
        if related.empty:
            continue
        outgoing = related[related["sender_account"] == acc]
        score = int(related["risk_score"].max())
        out_max = int(outgoing["risk_score"].max()) if not outgoing.empty else 0
        structural = (
            acc in chain_accounts
            or acc in fan_in
            or acc in same_second
            or acc in transit_accounts
            or acc in structuring_receivers
            or acc in split_accounts
        )
        # Получатель чужой ночной серии не становится высоким риском только из-за входящего перевода.
        if score >= HIGH_THRESHOLD and out_max < HIGH_THRESHOLD and not structural:
            score = 69

        reasons = []
        covered: set[str] = set()
        role = roles.get(acc, "обычный счёт")
        if acc in chain_accounts:
            chain = next(c for c in chains if acc in c["accounts"])
            path, amounts = chain["accounts"], chain["amounts"]
            covered |= {"peel_chain", "round_trip"}
            if path[0] == path[-1] == acc:
                reasons.append(
                    f"деньги вернулись на этот счёт через посредников: ушло {_fmt(amounts[0])}, "
                    f"вернулось {_fmt(amounts[-1])}"
                )
            elif acc == path[0]:
                reasons.append(f"начал цепочку из {len(path)} счетов переводом {_fmt(amounts[0])} на {path[1]}")
            elif acc == path[-1]:
                reasons.append(f"конец цепочки: получил {_fmt(amounts[-1])} от {path[-2]}")
            else:
                i = path.index(acc)
                kept = amounts[i - 1] - amounts[i]
                wait = (time_by_id[chain["tx_ids"][i]] - time_by_id[chain["tx_ids"][i - 1]]).total_seconds() / 60
                reasons.append(
                    f"посредник в цепочке: получил {_fmt(amounts[i - 1])} от {path[i - 1]} и через "
                    f"{max(wait, 1):.0f} мин передал {_fmt(amounts[i])} на {path[i + 1]}"
                    + (f", оставив {_fmt(kept)}" if kept > 0 else "")
                )
                covered.add("transit")
        for event in splits:
            if acc == event["source"]:
                reasons.append(f"источник разбиения: отправил крупную сумму на {event['hub']}")
            elif acc == event["hub"]:
                reasons.append(f"разбил крупную сумму, которая снова собрана на {event['collector']}")
            elif acc == event["collector"]:
                reasons.append(f"на этом счёте снова собрана сумма, разбитая через {event['hub']}")
            elif acc in event.get("middles", []):
                reasons.append(f"часть разбитой суммы прошла через этот счёт от {event['hub']} к {event['collector']}")
            else:
                continue
            covered.add("split_collect")
            break
        if acc in fan_in:
            reasons.append(
                f"на счёт пришли переводы от {fan_in[acc]['n_senders']} разных людей на {_fmt(fan_in[acc]['total'])}"
            )
            covered |= {"fan_in", "fan_in_feed"}
        if acc in same_second:
            reasons.append(
                f"{same_second[acc]['n']} входящих переводов прошли в одну секунду "
                f":{same_second[acc]['second']:02d}"
            )
            covered.add("same_second")
        if acc in transit_accounts and "transit" not in covered:
            event = max((e for e in pass_events if e["account"] == acc), key=lambda e: e["in_amount"])
            reasons.append(
                f"счёт переслал {_fmt(event['out_amount'])} дальше через {max(event['minutes'], 1):.0f} мин после получения"
            )
            covered.add("transit")
        if role != "обычный счёт" and not reasons and role != "счёт со скачком между городами":
            reasons.append(f"роль счёта: {role}")
        for tx_row in related.itertuples(index=False):
            if len(reasons) >= 3:
                break
            if int(tx_row.risk_score) < MEDIUM_THRESHOLD and reasons:
                break
            incoming = tx_row.receiver_account == acc
            for name, reason in tx_row.flag_reasons:
                group = {"night_small": "night", "structuring_repeat": "structuring"}.get(name, name)
                if group in covered:
                    continue
                if incoming and name in {"young_account", "unusual_amount", "geo_jump"}:
                    continue
                if name == "young_pass" and acc not in transit_accounts:
                    continue
                covered.add(group)
                if name == "structuring":
                    reason = dict(tx_row.flag_reasons).get("structuring_repeat", reason)
                reasons.append(f"{reason} ({tx_row.transaction_id})")
                if name == "geo_jump" and tx_row.transaction_id in geo_context and len(reasons) < 3:
                    reasons.append(geo_context[tx_row.transaction_id])
                if len(reasons) >= 3:
                    break
        if not reasons and not related.empty:
            top = related.iloc[0]
            if top["flag_reasons"]:
                reasons.append(
                    f"связан с операцией {top['transaction_id']}: {top['flag_reasons'][0][1]}"
                )
        if score == 69 and out_max < HIGH_THRESHOLD and not structural:
            note = "высокий риск пришёл вместе с входящим переводом, своих исходящих операций с высоким риском нет"
            reasons = [note, *[r for r in reasons if r != note]][:3]
        if not reasons:
            reasons = ["обычный счёт без заметных признаков риска"]
        account_rows.append(
            {
                "account": acc,
                "risk_score": score,
                "risk_level": risk_level(score),
                "role": role,
                "reasons": reasons[:3],
                "reason_text": "; ".join(reasons[:3]),
                "n_tx": int(len(related)),
                "max_tx_score": int(related["risk_score"].max()),
            }
        )

    account_scores = pd.DataFrame(account_rows).sort_values(
        ["risk_score", "n_tx"], ascending=[False, False]
    ).reset_index(drop=True)

    results = tx_scores[["transaction_id", "risk_score"]].sort_values("transaction_id")
    attention = tx_scores[tx_scores["needs_attention"]].copy()

    return {
        "transactions": tx_scores,
        "accounts": account_scores,
        "results": results,
        "chains": chains,
        "attention": attention,
        "fan_in": fan_in,
        "same_second": same_second,
        "chain_tx_ids": chain_tx_ids,
        "roles": roles,
        "splits": splits,
        "rule_stats": _rule_stats(tx_scores),
        "thresholds": threshold_notes(df),
        "geo_jumps": geo_jumps,
    }
