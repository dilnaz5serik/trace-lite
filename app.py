import hashlib
import time
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.assistant import explain_account
from src.charts import PLOTLY_CONFIG, bar_chart, donut_chart, market_chart, mini_bars_svg, sparkline_svg
from src.communities import community_of, find_communities
from src.crypto import find_bank_crypto_links, load_crypto_transfers
from src.graph_view import (
    build_graph,
    chain_scheme,
    ego_subgraph,
    plot_ego_graph,
    scheme_subgraph,
    split_scheme,
)
from src.loader import DataError, dataset_summary, load_transactions
from src.report import build_account_report, build_graph_links, build_summary_csv, build_summary_report
from src.scoring import FLOOR_LABELS, HIGH_THRESHOLD, MEDIUM_FLOORS, MEDIUM_THRESHOLD, RULE_WEIGHTS, SCHEME_FLOORS, analyze

ROOT = Path(__file__).resolve().parent
DEMO_FILE = ROOT / "transactions.csv"
DEMO_CRYPTO = ROOT / "crypto_transfers.csv"

st.set_page_config(page_title="TRACE Lite", layout="wide", initial_sidebar_state="expanded")


def analysis_version() -> str:
    files = [ROOT / "src" / "loader.py", ROOT / "src" / "scoring.py", ROOT / "src" / "graph_view.py"]
    return "|".join(f"{path.name}:{path.stat().st_mtime_ns}" for path in files)


@st.cache_data(show_spinner=False)
def run_analysis(file_bytes: bytes, version: str) -> dict:
    df = load_transactions(BytesIO(file_bytes))
    result = analyze(df)
    result["raw"] = df
    result["summary"] = dataset_summary(df)
    return result


def money(value: float) -> str:
    return f"{value:,.0f} ₸".replace(",", " ")


def money_compact(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f} млн ₸".replace(".", ",")
    if abs(value) >= 1_000:
        return f"{value / 1_000:.0f} тыс. ₸"
    return money(value)


def pd_cut(series, bins, labels):
    return pd.cut(series, bins=bins, labels=labels, right=True, include_lowest=True)


def labeled(df, mapping: dict):
    return df.rename(columns=mapping)


def show_chart(fig) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def daily_series(df: pd.DataFrame, column: str | None = None) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    work = df.copy()
    work["day"] = work["timestamp"].dt.floor("D")
    if column is None:
        series = work.groupby("day").size()
    else:
        series = work.groupby("day")[column].sum()
    return series.sort_index()


def daily_accounts(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    work = df.assign(day=df["timestamp"].dt.floor("D"))
    counts = {}
    for day, group in work.groupby("day"):
        counts[day] = pd.unique(group[["sender_account", "receiver_account"]].to_numpy().ravel()).size
    return pd.Series(counts).sort_index()


def day_change(series: pd.Series, inverse: bool = False) -> tuple[str, str]:
    if len(series) < 2:
        return "—", "нет сравнения"
    prev = float(series.iloc[-2])
    last = float(series.iloc[-1])
    if prev == 0:
        return ("новый день" if last else "без изменений"), "к предыдущему дню"
    delta = (last - prev) / prev * 100
    sign = "+" if delta >= 0 else ""
    if inverse:
        klass = "down" if delta > 0 else "up"
    else:
        klass = "up" if delta >= 0 else "down"
    return f'<span class="{klass}">{sign}{delta:.1f}%</span>', "к предыдущему дню"


def apply_theme() -> None:
    css_path = ROOT / "static" / "theme.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_topbar(file_name: str | None = None) -> None:
    status = file_name or "файл не загружен"
    st.markdown(
        f"""
        <div class="topbar">
          <div class="topbar-brand">
            <div class="brand-mark"></div>
            <div>
              <div class="brand-name">TRACE Lite</div>
              <div class="brand-sub">Рабочее место банковского аналитика</div>
            </div>
          </div>
          <div class="topbar-meta">
            <span>Риск 0–100</span>
            <span>Очередь проверки</span>
            <span>{escape(status)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_intro(compact: bool = False) -> None:
    if compact:
        st.markdown(
            """
            <div class="ethics">
              Риск-скор — подсказка, куда смотреть внимательнее. Решение о проверке принимает человек.
              Система никого не обвиняет и не блокирует счета.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        """
        <div class="intro">
          <div class="eyebrow">Помощник аналитика</div>
          <h1>Очередь проверки транзакций</h1>
          <p>Загрузите CSV, получите риск с причинами и откройте цепочки посредников.
          Сначала смотрите связанные операции, затем отдельные счета.</p>
        </div>
        <div class="ethics">
          Это помощник аналитика, а не автоматический судья. Риск-скор — подсказка, куда посмотреть внимательнее.
          Решение о проверке принимает человек. Система никого не обвиняет и не блокирует счета.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(items: list) -> None:
    cards = []
    for item in items:
        if isinstance(item, tuple):
            label, value = item
            hint = spark = foot_left = foot_right = ""
        else:
            label = item.get("label", "")
            value = item.get("value", "")
            hint = item.get("hint", "")
            spark = item.get("spark", "")
            foot_left = item.get("delta", "")
            foot_right = item.get("delta_note", "")
        hint_html = f'<div class="kpi-hint">{hint}</div>' if hint else ""
        spark_html = spark or ""
        foot_html = (
            f'<div class="kpi-foot"><span>{foot_left}</span><span>{foot_right}</span></div>'
            if foot_left or foot_right
            else ""
        )
        cards.append(
            f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>{hint_html}{spark_html}{foot_html}</div>'
        )
    st.markdown(f'<div class="kpi-row">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_overview(payload: dict) -> None:
    raw = payload["raw"]
    tx = payload["transactions"]
    volume = daily_series(raw, "amount")
    counts = daily_series(raw).reindex(volume.index, fill_value=0)
    peak_day = volume.idxmax()
    left, right = st.columns((1.75, 1), gap="medium")
    with left:
        st.markdown(
            f'<div class="chart-card-title">Оборот и операции по дням</div>'
            f'<div class="chart-meta"><span>Линия — оборот, столбцы — число операций. Зелёный — оборот вырос, красный — снизился.</span>'
            f'<span>Пик {peak_day:%d.%m}: {money(float(volume.max()))}</span></div>',
            unsafe_allow_html=True,
        )
        show_chart(market_chart(volume.index, volume.values, counts.values))
    with right:
        st.markdown('<div class="chart-card-title">Распределение риска</div>', unsafe_allow_html=True)
        levels = tx["risk_level"].value_counts()
        labels = ["низкий", "средний", "высокий"]
        values = [int(levels.get(name, 0)) for name in labels]
        high_share = 100 * values[2] / max(sum(values), 1)
        show_chart(
            donut_chart(
                labels,
                values,
                center=f"{high_share:.0f}%",
                subtitle="высокий риск",
            )
        )


def toggle_flag(key: str) -> None:
    st.session_state[key] = not st.session_state.get(key, False)


def chart_help_button(key: str) -> None:
    opened = st.session_state.get(key, False)
    st.button(
        "Скрыть объяснение графиков" if opened else "Объяснить графики",
        key=f"{key}_btn",
        icon=":material/help:",
        on_click=toggle_flag,
        args=(key,),
    )


def render_chart_help(key: str, items: list[tuple[str, str]]) -> None:
    if not st.session_state.get(key, False):
        return
    cards = "".join(
        f'<div class="help-card"><div class="help-title">{escape(title)}</div>'
        f'<div class="help-text">{escape(text)}</div></div>'
        for title, text in items
    )
    st.markdown(f'<div class="help-grid">{cards}</div>', unsafe_allow_html=True)


def overview_help(payload: dict) -> list[tuple[str, str]]:
    raw = payload["raw"]
    tx = payload["transactions"]
    counts = daily_series(raw)
    volume = daily_series(raw, "amount")
    accounts = daily_accounts(raw)
    high = tx[tx["risk_score"] >= HIGH_THRESHOLD]
    high_daily = daily_series(high).reindex(counts.index, fill_value=0)
    levels = tx["risk_level"].value_counts()
    high_peak = (
        f"Больше всего таких операций было {high_daily.idxmax():%d.%m}: {int(high_daily.max())}."
        if high_daily.max() > 0
        else "Операций с высоким риском в файле нет."
    )
    return [
        (
            "Транзакции",
            f"Линия показывает, сколько операций было в каждый день. Самый активный день — "
            f"{counts.idxmax():%d.%m}, число операций — {int(counts.max())}. Процент внизу сравнивает последний день файла с предыдущим.",
        ),
        (
            "Счета",
            f"Линия показывает, сколько разных счетов участвовало в операциях в каждый день. "
            f"Максимум был {accounts.idxmax():%d.%m}, число счетов — {int(accounts.max())}.",
        ),
        (
            "Общая сумма",
            f"Линия показывает сумму всех переводов за день. Пик — {volume.idxmax():%d.%m}: "
            f"{money(float(volume.max()))}. Процент внизу сравнивает последний день файла с предыдущим.",
        ),
        (
            "Высокий риск",
            f"Каждый столбик — число операций с оценкой {HIGH_THRESHOLD} и выше за один день. "
            f"Красный столбик — подозрительных операций стало больше, чем днём раньше, зелёный — столько же или меньше. {high_peak}",
        ),
        (
            "Оборот и операции по дням",
            "Верхняя линия — сумма переводов за день. Нижние столбцы — число операций в тот же день. "
            "Цвет столбца зависит от оборота: зелёный, если оборот не упал по сравнению с прошлым днём, красный — если упал. "
            "Наведите курсор на день, чтобы увидеть точные значения.",
        ),
        (
            "Распределение риска",
            f"Кольцо делит операции по уровню риска: низкий — {int(levels.get('низкий', 0))}, "
            f"средний — {int(levels.get('средний', 0))}, высокий — {int(levels.get('высокий', 0))}. "
            "Число в центре — доля операций с высоким риском.",
        ),
    ]


def render_overview_tools(payload: dict) -> None:
    with st.container(horizontal=True, vertical_alignment="center", key="overview_tools"):
        chart_help_button("help_overview")
        st.download_button(
            "Скачать краткий отчёт",
            data=build_summary_report(payload, st.session_state.source_name, st.session_state.review_marks),
            file_name="trace_summary.html",
            mime="text/html",
            icon=":material/description:",
            key="dl_summary",
            on_click="ignore",
            help="Краткая сводка анализа. Открывается в браузере, через печать можно сохранить в PDF.",
        )
        st.download_button(
            "Отчёт в CSV",
            data=build_summary_csv(payload, st.session_state.source_name, st.session_state.review_marks),
            file_name="trace_summary.csv",
            mime="text/csv",
            icon=":material/table:",
            key="dl_summary_csv",
            on_click="ignore",
            help="Та же сводка анализа одной таблицей: сводка, признаки, цепочки, счета и операции.",
        )
        st.download_button(
            "Скачать results.csv",
            data=payload["results"].to_csv(index=False).encode("utf-8"),
            file_name="results.csv",
            mime="text/csv",
            icon=":material/download:",
            key="dl_results_top",
            on_click="ignore",
            help="Оценка риска для каждой операции: transaction_id, risk_score.",
        )
        st.download_button(
            "Скачать связи графа",
            data=build_graph_links(payload["graph"], payload),
            file_name="graph_links.csv",
            mime="text/csv",
            icon=":material/hub:",
            key="dl_links_top",
            on_click="ignore",
            help="Все связи между счетами: суммы, число операций, риск и роли.",
        )
    if st.session_state.get("help_overview"):
        items = overview_help(payload)
        if st.session_state.get("main_view", "С чего начать") != "С чего начать":
            items = items[:4]
        render_chart_help("help_overview", items)


def render_sidebar(loaded: bool) -> str | None:
    with st.sidebar:
        st.markdown(
            '<div class="side-brand"><strong>TRACE Lite</strong><span>Разделы проверки</span></div>',
            unsafe_allow_html=True,
        )
        if not loaded:
            st.caption("Загрузите CSV, затем откройте нужный раздел.")
            return None
        if st.session_state.get("main_view") not in VIEWS:
            st.session_state.main_view = "С чего начать"
        view = st.radio("Раздел", VIEWS, key="main_view")
        st.caption("С чего начать — очередь. Риски — оценки. Граф — связи.")
        return view


def button_row(name: str):
    return st.container(horizontal=True, vertical_alignment="center", key=f"btnrow_{name}")


def render_action_panel(title: str, note: str) -> None:
    st.markdown(
        f'<div class="action-panel"><div class="action-kicker">Действия</div>'
        f'<div class="action-title">{escape(title)}</div>'
        f'<p class="action-note">{escape(note)}</p></div>',
        unsafe_allow_html=True,
    )


def loading_panel_html(title: str) -> str:
    return f"""
    <div class="count-panel">
      <div class="count-kicker">Идёт анализ</div>
      <div class="count-title">{escape(title)}</div>
      <p class="count-note">Проверяю колонки, считаю риск и собираю связи между счетами.</p>
      <div class="count-bar pulse"><span></span></div>
    </div>
    """


def count_animation_html(summary: dict, high_n: int) -> str:
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@500;600;700&display=swap" rel="stylesheet">
      <style>
        html, body {{ margin: 0; background: #0a0a0a; color: #f3f3f3; font-family: "IBM Plex Sans", "Segoe UI", sans-serif; }}
        .count-panel {{
          padding: 18px; border: 1px solid #2c2c2c; border-radius: 16px;
          background: #141414;
        }}
        .kicker {{ color: #f08a2a; font-size: 13px; letter-spacing: 0.06em; text-transform: uppercase; }}
        .title {{ margin: 6px 0 14px; font-size: 24px; font-weight: 700; }}
        .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
        .kpi {{ padding: 14px; border-radius: 14px; border: 1px solid #2c2c2c; background: #1a1a1a; }}
        .label {{ color: #b5b5b5; font-size: 13px; }}
        .value {{ margin-top: 6px; font-size: 28px; font-weight: 700; font-variant-numeric: tabular-nums; }}
        .bar {{ margin-top: 14px; height: 8px; border-radius: 999px; background: rgba(255,255,255,0.06); overflow: hidden; }}
        .bar span {{ display: block; height: 100%; width: 0%; background: linear-gradient(90deg, #d36b16, #f08a2a); }}
        @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr 1fr; }} .value {{ font-size: 24px; }} }}
      </style>
    </head>
    <body>
      <div class="count-panel">
        <div class="kicker">Идёт анализ</div>
        <div class="title" id="title">Считаю транзакции и счета</div>
        <div class="grid">
          <div class="kpi"><div class="label">Транзакции</div><div class="value" id="tx">0</div></div>
          <div class="kpi"><div class="label">Счета</div><div class="value" id="acc">0</div></div>
          <div class="kpi"><div class="label">Общая сумма</div><div class="value" id="sum">0 ₸</div></div>
          <div class="kpi"><div class="label">Высокий риск</div><div class="value" id="high">0</div></div>
        </div>
        <div class="bar"><span id="bar"></span></div>
      </div>
      <script>
        const targets = {{
          tx: {int(summary["n_transactions"])},
          acc: {int(summary["n_accounts"])},
          sum: {float(summary["total_amount"])},
          high: {int(high_n)}
        }};
        const duration = 1800;
        const start = performance.now();
        const money = (n) => Math.round(n).toString().replace(/\\B(?=(\\d{{3}})+(?!\\d))/g, " ") + " ₸";
        function frame(now) {{
          const t = Math.min(1, (now - start) / duration);
          const eased = 1 - Math.pow(1 - t, 3);
          document.getElementById("tx").textContent = Math.round(targets.tx * eased);
          document.getElementById("acc").textContent = Math.round(targets.acc * eased);
          document.getElementById("sum").textContent = money(targets.sum * eased);
          document.getElementById("high").textContent = Math.round(targets.high * eased);
          document.getElementById("bar").style.width = Math.round(eased * 100) + "%";
          document.getElementById("title").textContent =
            t < 0.45 ? "Считаю транзакции и счета" : t < 0.8 ? "Считаю сумму и риск" : "Собираю итоговые цифры";
          if (t < 1) requestAnimationFrame(frame);
        }}
        requestAnimationFrame(frame);
      </script>
    </body>
    </html>
    """


def reason_explain(reason: str) -> tuple[str, str]:
    text = reason.lower()
    if "вернулись" in text:
        return "Круговой возврат", "Деньги прошли через посредников и вернулись на исходный счёт почти в том же размере."
    if "скачок между городами" in text:
        return "Скачок между городами", "Две операции одного счёта прошли в разных городах быстрее, чем можно доехать. Для карты и банкомата это высокий риск, для онлайн-канала — средний."
    if "обычно счёт работает в городе" in text:
        return "Домашний город счёта", "Почти все операции счёта идут из одного города, поэтому внезапная операция из другого выделяется."
    if "вошёл в сбор" in text:
        return "Участие в сборе", "Перевод пришёл на счёт-сборщик, который затем вывел собранные деньги дальше."
    if "одну и ту же секунду" in text or "одну секунду" in text:
        return "Переводы в одну секунду", "Несколько входящих платежей пришли в одну и ту же секунду минуты. Так выглядит согласованная отправка, а не случайные переводы."
    if "роль счёта" in text:
        return "Роль счёта", "Роль показывает место счёта в схеме: источник, посредник, сборщик или вывод денег."
    if "цепочк" in text:
        return "Цепочка посредников", "Сумма на каждом шаге чуть уменьшается. Так выглядит быстрый проход денег через несколько счетов."
    if "разбит" in text or "собрана" in text or "собрал" in text:
        return "Дробление и сбор", "Крупная сумма ушла частями и снова собралась на другом счёте. Это стоит сверить по времени."
    if "разных людей" in text:
        return "Много входящих переводов", "На счёт за короткое время пришли деньги от разных отправителей."
    if "переслал" in text or "сразу" in text:
        return "Быстрый транзит", "Деньги почти сразу ушли дальше. Счёт мог быть промежуточным."
    if "порог" in text or "чуть ниже" in text:
        return "Сумма у круглого порога", "Перевод чуть ниже 50 000 или 100 000. Такой приём иногда используют, чтобы не привлекать внимание."
    if "новый счёт" in text:
        return "Новый счёт и крупная сумма", "Счёт недавно открыт и сразу участвует в крупном движении денег. Сам возраст счёта ничего не доказывает."
    if "серия" in text:
        return "Серия переводов", "Несколько операций ушли почти подряд. Их нужно смотреть вместе."
    if "ноч" in text:
        return "Ночная операция", "Перевод прошёл ночью. Ночь сама по себе не делает операцию высоким риском."
    if "выше обычной" in text or "раз выше" in text:
        return "Сумма выше обычной", "Для этого счёта сумма заметно больше привычных переводов."
    if "крупный перевод" in text or "крупная сумма" in text:
        return "Крупная сумма", "Сумма большая, но высокий риск ставится только вместе с другими признаками."
    if "обычная операция" in text or "обычный счёт" in text:
        return "Заметных признаков нет", "Система не нашла правил, которые поднимают риск этой записи."
    if "входящим переводом" in text:
        return "Риск пришёл вместе с входящим переводом", "У самого счёта нет исходящих операций с высоким риском."
    return "Признак риска", "Этот признак участвует в оценке. Его нужно сверить с соседними операциями."


def render_explain_card(title: str, score: int, level: str, facts: list[tuple[str, str]], reasons: list[str], note: str) -> None:
    fact_html = "".join(
        f'<div class="fact"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in facts
    )
    reason_html = []
    for reason in reasons:
        heading, detail = reason_explain(reason)
        reason_html.append(
            f'<article class="reason-card"><div class="reason-heading">{escape(heading)}</div>'
            f'<p class="reason-main">{escape(reason)}</p>'
            f'<p class="reason-detail">{escape(detail)}</p></article>'
        )
    level_class = "high" if score >= 70 else "mid" if score >= 40 else "low"
    st.markdown(
        f"""
        <section class="explain">
          <div class="explain-head">
            <div>
              <div class="count-kicker">Разбор</div>
              <div class="explain-name">{escape(title)}</div>
            </div>
            <div class="score-pill {level_class}">{score} · {escape(level)}</div>
          </div>
          <div class="fact-grid">{fact_html}</div>
          <div class="explain-title">Почему такая оценка</div>
          <div class="reason-grid">{''.join(reason_html)}</div>
          <p class="explain-note">{escape(note)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


VIEWS = ["С чего начать", "Данные", "Риски", "Граф", "Расследование"]


def open_demo() -> None:
    # A new uploader key drops the previously uploaded file so the demo stays open.
    st.session_state.upload_round = st.session_state.get("upload_round", 0) + 1
    st.session_state.demo_requested = True


def mark_for_review(tx_id: str) -> None:
    st.session_state.review_marks = set(st.session_state.get("review_marks", set())) | {tx_id}


def chain_summary(chain: dict) -> str:
    amounts = chain["amounts"]
    hours = (chain["end"] - chain["start"]).total_seconds() / 3600
    duration = f"{hours:.1f}".replace(".", ",")
    return f"{money(amounts[0])} → {money(amounts[-1])} за {duration} ч"


def go_to(view: str, account: str | None = None, tx_id: str | None = None) -> None:
    st.session_state.main_view = view
    if account:
        st.session_state.graph_chain = tx_id
        st.session_state.graph_account = account
        st.session_state.risk_account = account
        st.session_state.case_account = account
    if tx_id:
        st.session_state.chosen_tx = tx_id


def chain_for_account(chains: list[dict], account: str, tx_id: str | None = None) -> dict | None:
    for chain in chains:
        if tx_id in chain["tx_ids"] and account in chain["accounts"]:
            return chain
    for chain in chains:
        if account in chain["accounts"]:
            return chain
    return None


CHAIN_TONES = 8


def chain_box(prefix: str, number: int):
    tone = (number - 1) % CHAIN_TONES
    return st.container(key=f"chainbox_t{tone}_{prefix}_{number}")


def render_chain_head(number: int, title: str, body: str) -> None:
    st.markdown(
        f'<div class="chain-head"><div class="chain-num">{number}</div><div class="chain-head-text">'
        f'<div class="chain-title">{escape(title)}</div>'
        f'<p class="chain-body">{escape(body)}</p></div></div>',
        unsafe_allow_html=True,
    )


def split_for_account(splits: list[dict], account: str) -> dict | None:
    for event in splits:
        if account in split_scheme(event)["nodes"]:
            return event
    return None


def render_split_card(event: dict, number: int, prefix: str, with_button: bool = True) -> None:
    minutes = (event["end"] - event["start"]).total_seconds() / 60
    middles = ", ".join(event["middles"])
    with chain_box(prefix, number):
        render_chain_head(
            number,
            f'{event["source"]} → {event["hub"]} → посредники ({len(event["middles"])}) → {event["collector"]}',
            f'{money(event["in_amount"])} разбито и {money(event["out_amount"])} снова собрано за {minutes:.0f} мин. '
            f'Посредники: {middles}. Операции: {", ".join(dict.fromkeys(event["tx_ids"]))}.',
        )
        if with_button:
            st.button(
                f"Показать разбиение {number} на графе",
                key=f"{prefix}_{number}",
                type="secondary",
                on_click=go_to,
                kwargs={"view": "Граф", "account": event["hub"], "tx_id": event["in_id"]},
            )


def render_chain_path(chain: dict, roles: dict[str, str], focus: str | None = None) -> None:
    path = chain["accounts"]
    amounts = chain["amounts"]
    last = len(path) - 1
    steps = []
    for i, account in enumerate(path):
        role = roles.get(account, "счёт")
        if i < last:
            amount, verb = amounts[i], "отправил"
        else:
            amount, verb = amounts[-1], "получил"
        focus_class = " focus" if account == focus else ""
        arrow = '<div class="path-arrow" aria-hidden="true">→</div>' if i > 0 else ""
        steps.append(
            f'<div class="path-item">{arrow}<div class="path-step{focus_class}"><strong>{escape(account)}</strong>'
            f'<span>{escape(role)}</span>'
            f'<div class="path-amount"><small>{verb}</small>{escape(money(amount))}</div></div></div>'
        )
    st.markdown(f'<div class="path-row">{"".join(steps)}</div>', unsafe_allow_html=True)


def show_table(df, height: int = 420) -> None:
    config = {}
    if "причины" in df.columns:
        config["причины"] = st.column_config.TextColumn("причины", width="large")
    if "сумма" in df.columns:
        config["сумма"] = st.column_config.NumberColumn("сумма", format="%d")
    if "риск" in df.columns:
        config["риск"] = st.column_config.NumberColumn("риск", format="%d")
    st.dataframe(df, width="stretch", hide_index=True, height=height, column_config=config or None)


def main() -> None:
    apply_theme()
    loaded = "source_bytes" in st.session_state
    render_sidebar(loaded)
    render_topbar(st.session_state.get("source_name") if loaded else None)
    render_intro(compact=loaded)

    upload_label = "Загрузить другой CSV" if loaded else "1. Загрузка CSV"
    upload_box = st.expander(upload_label, expanded=not loaded)
    with upload_box:
        st.write(
            "Загрузите файл с транзакциями. Система проверит колонки и дальше посчитает риски и граф "
            "уже по загруженным данным. Файл `transactions.csv` на 1000 операций — только пример для проверки и видео."
        )
        uploaded = st.file_uploader(
            "CSV с транзакциями", type=["csv"], key=f"upload_{st.session_state.get('upload_round', 0)}"
        )
        st.button("Открыть пример transactions.csv", type="primary", on_click=open_demo)
        st.caption(
            "Нужны колонки: transaction_id, timestamp, sender_account, receiver_account, "
            "amount, channel, city, sender_account_age_days."
        )

    incoming_name = None
    incoming_bytes = None
    if uploaded is not None:
        incoming_name = uploaded.name
        incoming_bytes = uploaded.getvalue()
    elif st.session_state.pop("demo_requested", False) and DEMO_FILE.exists():
        incoming_name = "transactions.csv"
        incoming_bytes = DEMO_FILE.read_bytes()

    if incoming_bytes is not None and st.session_state.get("source_bytes") != incoming_bytes:
        st.session_state.source_name = incoming_name
        st.session_state.source_bytes = incoming_bytes
        st.session_state.pop("count_anim_for", None)
        st.rerun()

    if "source_bytes" not in st.session_state:
        st.session_state.pop("count_anim_for", None)
        st.warning("Сначала загрузите CSV. Без файла анализ не запускается.")
        st.markdown(
            """
            <div class="steps">
              <div class="step"><span>Шаг 1</span><strong>Загрузка</strong><p>Откройте CSV или пример. Система проверит колонки и формат сумм.</p></div>
              <div class="step"><span>Шаг 2</span><strong>Данные</strong><p>Таблица операций, число счетов, общая сумма и оборот по дням.</p></div>
              <div class="step"><span>Шаг 3</span><strong>Риски</strong><p>Список по убыванию риска и 1–3 причины каждой оценки.</p></div>
              <div class="step"><span>Шаг 4</span><strong>Граф</strong><p>Счёт из цепочки и соседи на 1–2 шага с ролями.</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="intro">
              <div class="eyebrow">Что увидит аналитик после загрузки</div>
              <p>Сводка по файлу, очередь цепочек и счетов, распределение риска, операции по часам
              и граф связей. Крупный обычный перевод сам по себе не становится высоким риском.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    anim_token = hashlib.sha256(st.session_state.source_bytes).hexdigest() + analysis_version()
    animate = st.session_state.get("count_anim_for") != anim_token
    status_slot = st.empty()
    if animate:
        status_slot.markdown(loading_panel_html("Проверяю файл и считаю риск"), unsafe_allow_html=True)

    try:
        payload = run_analysis(st.session_state.source_bytes, analysis_version())
        if animate:
            status_slot.markdown(loading_panel_html("Собираю граф связей"), unsafe_allow_html=True)
        payload["graph"] = build_graph(payload["raw"])
        payload["communities"] = find_communities(payload["graph"], payload["accounts"])
    except DataError as exc:
        status_slot.empty()
        st.error(str(exc))
        st.session_state.pop("source_bytes", None)
        return
    except Exception:
        status_slot.empty()
        st.error("Файл не удалось обработать. Проверьте формат CSV и попробуйте снова.")
        st.session_state.pop("source_bytes", None)
        return

    if "review_marks" not in st.session_state:
        st.session_state.review_marks = set()

    summary = payload["summary"]
    high_n = int((payload["transactions"]["risk_score"] >= 70).sum())
    if animate:
        status_slot.empty()
        components.html(count_animation_html(summary, high_n), height=340, scrolling=False)
        time.sleep(2.0)
        st.session_state.count_anim_for = anim_token
        st.rerun()
    tx_daily = daily_series(payload["raw"])
    vol_daily = daily_series(payload["raw"], "amount")
    acc_daily = daily_accounts(payload["raw"])
    high_tx = payload["transactions"][payload["transactions"]["risk_score"] >= 70]
    high_daily = daily_series(high_tx).reindex(tx_daily.index, fill_value=0)
    tx_delta, tx_note = day_change(tx_daily)
    vol_delta, vol_note = day_change(vol_daily)
    high_delta, high_note = day_change(high_daily, inverse=True)
    render_kpis(
        [
            {
                "label": "Транзакции",
                "value": str(summary["n_transactions"]),
                "hint": "операций в файле",
                "spark": sparkline_svg(list(tx_daily.values)),
                "delta": tx_delta,
                "delta_note": tx_note,
            },
            {
                "label": "Счета",
                "value": str(summary["n_accounts"]),
                "hint": "уникальных счетов",
                "spark": sparkline_svg(list(acc_daily.values)),
                "delta": f"{summary['period_start']:%d.%m}–{summary['period_end']:%d.%m}",
                "delta_note": "период файла",
            },
            {
                "label": "Общая сумма",
                "value": money_compact(summary["total_amount"]),
                "hint": money(summary["total_amount"]),
                "spark": sparkline_svg(list(vol_daily.values)),
                "delta": vol_delta,
                "delta_note": vol_note,
            },
            {
                "label": "Высокий риск",
                "value": str(high_n),
                "hint": "оценка 70–100",
                "spark": mini_bars_svg([int(v) for v in high_daily.values], inverse=True),
                "delta": high_delta,
                "delta_note": high_note,
            },
        ]
    )
    render_overview_tools(payload)

    view = st.session_state.get("main_view", "С чего начать")
    if view not in VIEWS:
        view = "С чего начать"

    if view == "С чего начать":
        st.subheader("С чего начать проверку")
        st.write(
            "Список ниже — очередь для аналитика, а не приговор. "
            "Сначала смотрите цепочки посредников, затем счета с высоким риском и отдельные операции."
        )
        if payload["chains"]:
            st.markdown("**1. Цепочки посредников**")
            for i, chain in enumerate(payload["chains"], start=1):
                focus = chain["accounts"][1] if len(chain["accounts"]) > 1 else chain["accounts"][0]
                kind = "круговой возврат" if chain["accounts"][0] == chain["accounts"][-1] else "проход через посредников"
                with chain_box("start", i):
                    render_chain_head(
                        i,
                        " → ".join(chain["accounts"]),
                        f'{chain_summary(chain)} · {kind}. Операции: {", ".join(chain["tx_ids"])}.',
                    )
                    st.button(
                        f"Открыть граф цепочки {i}",
                        key=f"start_chain_{i}",
                        type="secondary",
                        on_click=go_to,
                        kwargs={"view": "Граф", "account": focus, "tx_id": chain["tx_ids"][0]},
                    )
        else:
            st.write("Цепочки посредников не найдены. Начните со счетов с высоким риском.")

        if payload.get("splits"):
            st.markdown("**Разбиение и повторный сбор**")
            for i, event in enumerate(payload["splits"], start=1):
                render_split_card(event, i, "startsplit")

        st.markdown("**2. Счета, с которых удобно начать**")
        start_accounts = payload["accounts"][payload["accounts"]["risk_score"] >= HIGH_THRESHOLD].head(8)
        if start_accounts.empty:
            start_accounts = payload["accounts"].head(8)
        show_table(
            labeled(
                start_accounts[["account", "role", "risk_score", "risk_level", "reason_text"]],
                {
                    "account": "счёт",
                    "role": "роль",
                    "risk_score": "риск",
                    "risk_level": "уровень",
                    "reason_text": "причины",
                },
            ),
            height=280,
        )
        start_acc = st.selectbox(
            "Счёт из очереди",
            start_accounts["account"].tolist() or payload["accounts"]["account"].tolist(),
            key="start_account",
        )
        render_action_panel(
            f"Счёт {start_acc}",
            "Карточка открывает разбор и отчёт. Связи показывают соседние счета на графе.",
        )
        with button_row("start_account"):
            st.button(
                "Открыть карточку счёта",
                type="secondary",
                on_click=go_to,
                kwargs={"view": "Расследование", "account": start_acc},
            )
            st.button(
                "Показать связи счёта",
                type="primary",
                on_click=go_to,
                kwargs={"view": "Граф", "account": start_acc},
            )

        st.markdown("**3. Операции с высоким риском**")
        top_tx = payload["transactions"][payload["transactions"]["risk_score"] >= HIGH_THRESHOLD].head(10)
        show_table(
            labeled(
                top_tx[
                    ["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "risk_score", "reason_text"]
                ],
                {
                    "transaction_id": "операция",
                    "timestamp": "время",
                    "sender_account": "отправитель",
                    "receiver_account": "получатель",
                    "amount": "сумма",
                    "risk_score": "риск",
                    "reason_text": "причины",
                },
            ),
            height=320,
        )
        tx_choices = top_tx["transaction_id"].tolist() or payload["transactions"]["transaction_id"].tolist()
        if tx_choices:
            start_tx = st.selectbox("Операция из очереди", tx_choices, key="start_tx")
            tx_row = payload["transactions"][payload["transactions"]["transaction_id"] == start_tx].iloc[0]
            render_action_panel(
                f"Операция {start_tx}",
                "Сначала разберите причины риска, затем откройте отправителя или получателя на графе.",
            )
            with button_row("start_tx"):
                st.button(
                    "Разобрать операцию",
                    type="primary",
                    on_click=go_to,
                    kwargs={"view": "Риски", "tx_id": start_tx},
                )
                st.button(
                    "Открыть отправителя",
                    type="secondary",
                    on_click=go_to,
                    kwargs={"view": "Граф", "account": tx_row.sender_account, "tx_id": start_tx},
                )
                st.button(
                    "Открыть получателя",
                    type="secondary",
                    on_click=go_to,
                    kwargs={"view": "Граф", "account": tx_row.receiver_account, "tx_id": start_tx},
                )

        st.subheader("Общая картина по файлу")
        render_overview(payload)

    if view == "Данные":
        st.write(
            f"**{summary['n_transactions']}** транзакций · "
            f"**{summary['n_accounts']}** счетов · "
            f"общая сумма **{money(summary['total_amount'])}** · "
            f"период **{summary['period_start']:%d.%m.%Y}–{summary['period_end']:%d.%m.%Y}**"
        )
        show_table(
            labeled(
                payload["raw"],
                {
                    "transaction_id": "операция",
                    "timestamp": "время",
                    "sender_account": "отправитель",
                    "receiver_account": "получатель",
                    "amount": "сумма",
                    "channel": "канал",
                    "city": "город",
                    "sender_account_age_days": "возраст счёта, дни",
                },
            )
        )
        amounts = payload["raw"]["amount"]
        bins = [0, 10_000, 50_000, 100_000, 500_000, max(500_001, float(amounts.max()) + 1)]
        labels = ["до 10 тыс.", "10–50 тыс.", "50–100 тыс.", "100–500 тыс.", "больше 500 тыс."]
        grouped = amounts.groupby(pd_cut(amounts, bins, labels), observed=False).size()
        hours = payload["raw"].assign(hour=payload["raw"]["timestamp"].dt.hour).groupby("hour").size()
        chart_help_button("help_data")
        render_chart_help(
            "help_data",
            [
                (
                    "Суммы по диапазонам",
                    f"Столбец показывает, сколько операций попало в каждый диапазон сумм. "
                    f"Чаще всего встречаются переводы «{grouped.idxmax()}»: {int(grouped.max())}.",
                ),
                (
                    "Операции по часам",
                    f"Столбец показывает число операций в каждый час суток за весь период. "
                    f"Самый загруженный час — {int(hours.idxmax()):02d}:00, число операций — {int(hours.max())}.",
                ),
                (
                    "Оборот и число операций",
                    "Линия — сумма переводов за день, столбцы — число операций. "
                    "Зелёный столбец означает, что оборот не упал по сравнению с прошлым днём, красный — что упал.",
                ),
            ],
        )
        left, right = st.columns(2)
        with left:
            st.subheader("Суммы по диапазонам")
            show_chart(bar_chart(grouped))
        with right:
            st.subheader("Операции по часам")
            show_chart(bar_chart(hours))
        st.subheader("Оборот и число операций")
        volume = daily_series(payload["raw"], "amount")
        counts = daily_series(payload["raw"]).reindex(volume.index, fill_value=0)
        show_chart(market_chart(volume.index, volume.values, counts.values, height=400))

    if view == "Риски":
        tx = payload["transactions"]
        high_n = int((tx["risk_score"] >= 70).sum())
        st.subheader("2–3. Поиск аномалий и риск-скор")
        st.write(
            f"Высокий риск (70–100): **{high_n}**. "
            "Список отсортирован по риску. У каждой оценки есть причины. "
            "Крупная сумма сама по себе высокий риск не ставит."
        )
        st.caption("Уровни: низкий 0–39, средний 40–69, высокий 70–100. Подозрительной считается оценка 70 и выше.")
        st.subheader("Почему операция подозрительна")
        score_map = tx.set_index("transaction_id")["risk_score"].to_dict()
        if st.session_state.get("chosen_tx") not in set(tx["transaction_id"]):
            st.session_state.chosen_tx = tx["transaction_id"].tolist()[0]
        chosen_tx = st.selectbox(
            "Операция",
            tx["transaction_id"].tolist(),
            format_func=lambda tx_id: f"{tx_id} · риск {int(score_map[tx_id])}",
            key="chosen_tx",
        )
        row = tx[tx["transaction_id"] == chosen_tx].iloc[0]
        render_explain_card(
            f"{row.transaction_id}: {row.sender_account} → {row.receiver_account}",
            int(row.risk_score),
            row.risk_level,
            [
                ("Время", f"{row.timestamp:%d.%m.%Y %H:%M}"),
                ("Сумма", money(row.amount)),
                ("Канал", str(row.channel)),
                ("Город", str(row.city)),
                ("Возраст счёта отправителя", f"{int(row.sender_account_age_days)} дн."),
                ("Уровень", str(row.risk_level)),
            ],
            list(row.reasons),
            "Это подсказка аналитику, а не обвинение. Город, канал и возраст счёта сами по себе высокий риск не ставят.",
        )
        chain = next((item for item in payload["chains"] if chosen_tx in item["tx_ids"]), None)
        if chain:
            st.markdown(
                f'<div class="chain-card"><div class="chain-title">Эта операция входит в цепочку посредников</div>'
                f'<p class="chain-body">{escape(" → ".join(chain["accounts"]))}. '
                f'Суммы: {", ".join(money(amount) for amount in chain["amounts"])}.'
                f'{" Конец цепочки — банкомат." if chain["ends_at_atm"] else ""}</p></div>',
                unsafe_allow_html=True,
            )
        render_action_panel(
            f"Операция {chosen_tx}",
            "Отметьте запись для очереди проверки или откройте связанные счета на графе.",
        )
        with button_row("risk_tx"):
            st.button("Отметить для проверки", type="primary", on_click=mark_for_review, args=(chosen_tx,))
            st.button(
                "Счёт отправителя",
                type="secondary",
                on_click=go_to,
                kwargs={"view": "Граф", "account": row.sender_account, "tx_id": chosen_tx},
            )
            st.button(
                "Счёт получателя",
                type="secondary",
                on_click=go_to,
                kwargs={"view": "Граф", "account": row.receiver_account, "tx_id": chosen_tx},
            )
            csv_bytes = payload["results"].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Скачать results.csv",
                data=csv_bytes,
                file_name="results.csv",
                mime="text/csv",
                type="secondary",
            )
        if st.session_state.review_marks:
            st.caption("Отмечены для проверки: " + ", ".join(sorted(st.session_state.review_marks)))

        risk_filter = st.radio(
            "Какие операции показать",
            ["Подозрительные: средний и высокий риск", "Все операции"],
            horizontal=True,
        )
        filter_account = st.text_input("Фильтр по счёту", placeholder="Например, ACC0141")

        st.subheader("Список операций")
        show = tx[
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
        ]
        if risk_filter.startswith("Подозрительные"):
            show = show[show["risk_score"] >= 40]
        if filter_account.strip():
            needle = filter_account.strip().upper()
            show = show[
                show["sender_account"].str.upper().str.contains(needle, regex=False)
                | show["receiver_account"].str.upper().str.contains(needle, regex=False)
            ]
            if show.empty:
                st.info("По этому фильтру операций нет. Проверьте номер счёта или выберите «Все операции».")
        st.caption("Полный текст причин может не поместиться в ячейку. Разбор выбранной операции находится выше.")
        show_table(
            labeled(
                show,
                {
                    "transaction_id": "операция",
                    "timestamp": "время",
                    "sender_account": "отправитель",
                    "receiver_account": "получатель",
                    "amount": "сумма",
                    "risk_score": "риск",
                    "risk_level": "уровень",
                    "reason_text": "причины",
                },
            )
        )

        if not payload["attention"].empty:
            st.markdown("**Крупные переводы, которые стоит посмотреть отдельно**")
            st.caption("Итоговый риск ниже 70, потому что нет цепочки, транзита или повторяющегося дробления.")
            show_table(
                labeled(
                    payload["attention"][
                        ["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "risk_score", "reason_text"]
                    ],
                    {
                        "transaction_id": "операция",
                        "timestamp": "время",
                        "sender_account": "отправитель",
                        "receiver_account": "получатель",
                        "amount": "сумма",
                        "risk_score": "риск",
                        "reason_text": "причины",
                    },
                ),
                height=220,
            )

        score_bins = pd.cut(
            tx["risk_score"],
            bins=[-1, 39, 69, 100],
            labels=["0–39", "40–69", "70–100"],
        )
        st.subheader("Сколько операций в каждом уровне")
        show_chart(
            bar_chart(
                score_bins.value_counts().reindex(["0–39", "40–69", "70–100"]).fillna(0),
                height=260,
                colors=["#8ea0b5", "#f0b429", "#f07167"],
            )
        )
        with st.expander("Какие признаки риска используются и почему такие пороги"):
            st.markdown(
                f"""
Высокий риск начинается с **{HIGH_THRESHOLD}**. Один слабый признак сюда не поднимает оценку:
ночь, возраст счёта, город или канал сами по себе высокий риск не ставят.
Крупный перевод тоже сначала попадает в отдельный список, если нет схемы движения денег.

Правила из условия и их веса:
- сумма сильно выше обычной для счёта — {RULE_WEIGHTS['unusual_amount']};
- ночная операция — {RULE_WEIGHTS['night']}, серия переводов — {RULE_WEIGHTS['burst']} или {RULE_WEIGHTS['burst_night']} ночью;
- новый счёт сразу получает и отправляет крупную сумму — {RULE_WEIGHTS['young_pass']};
- деньги почти полностью уходят дальше в течение часа — {RULE_WEIGHTS['transit']};
- много входящих переводов от разных людей — {RULE_WEIGHTS['fan_in']}, участие в согласованном сборе с выводом — {RULE_WEIGHTS['fan_in_feed']};
- суммы чуть ниже круглого порога 50 000 или 100 000 — {RULE_WEIGHTS['structuring']}.

Свои признаки, которых нет в примерах условия:
- **цепочка посредников**, где сумма на каждом шаге чуть уменьшается — {RULE_WEIGHTS['peel_chain']};
- **разбиение и повторный сбор** крупной суммы — {RULE_WEIGHTS['split_collect']};
- **круговой возврат** денег на исходный счёт — {RULE_WEIGHTS['round_trip']};
- **входящие переводы в одну и ту же секунду** — {RULE_WEIGHTS['same_second']};
- **скачок между городами**: операции одного счёта из разных городов за час — {RULE_WEIGHTS['geo_jump']}.

Средний уровень начинается с {MEDIUM_THRESHOLD}. Высокий риск требует признака схемы:
цепочки, кругового возврата, транзита, повторного дробления, разбиения, сбора с выводом,
ночной серии или скачка между городами. Без схемы оценка не поднимается выше 69.
После 75 сумма весов плавно сжимается, а внутри одной схемы выше стоят более крупные переводы,
поэтому оценки не упираются все вместе в 100.
                """
            )
            st.markdown(
                "**Минимальные оценки**\n\n"
                "Итоговая оценка — это сумма весов, но не ниже минимума найденной схемы. "
                "Поэтому скачок между городами с весом "
                f"{RULE_WEIGHTS['geo_jump']} получает не меньше {SCHEME_FLOORS['geo_jump']}.\n\n"
                + "\n".join(f"- {FLOOR_LABELS[key]} — от {value};" for key, value in SCHEME_FLOORS.items())
                + "\n\nОтдельный заметный признак без схемы попадает в средний уровень:\n\n"
                + "\n".join(f"- {FLOOR_LABELS[key]} — от {value};" for key, value in MEDIUM_FLOORS.items())
            )
            st.markdown("**Пороги и их обоснование**")
            cards = "".join(
                f'<div class="help-card"><div class="help-title">{escape(item["признак"])}: '
                f'{escape(item["порог"])}</div>'
                f'<div class="help-text">{escape(item["почему"])}<br>'
                f'<em>В этом файле: {escape(item["в этом файле"])}.</em></div></div>'
                for item in payload.get("thresholds", [])
            )
            st.markdown(f'<div class="help-grid">{cards}</div>', unsafe_allow_html=True)
        st.subheader("Почему счёт подозрителен")
        if st.session_state.get("risk_account") not in set(payload["accounts"]["account"]):
            st.session_state.risk_account = payload["accounts"]["account"].tolist()[0]
        chosen_acc = st.selectbox("Счёт", payload["accounts"]["account"].tolist(), key="risk_account")
        acc_card = payload["accounts"][payload["accounts"]["account"] == chosen_acc].iloc[0]
        render_explain_card(
            f"Счёт {acc_card.account}",
            int(acc_card.risk_score),
            acc_card.risk_level,
            [
                ("Роль", str(acc_card.role)),
                ("Операций", str(int(acc_card.n_tx))),
                ("Максимальный риск операции", str(int(acc_card.max_tx_score))),
                ("Уровень", str(acc_card.risk_level)),
            ],
            list(acc_card.reasons),
            "Оценка счёта собирается из его операций и связей. Решение о проверке принимает аналитик.",
        )
        st.button(
            "Показать связи этого счёта",
            key="risk_to_graph",
            type="primary",
            on_click=go_to,
            kwargs={"view": "Граф", "account": chosen_acc},
        )

        st.subheader("Риск счетов")
        show_table(
            labeled(
                payload["accounts"][["account", "role", "risk_score", "risk_level", "reason_text", "n_tx"]],
                {
                    "account": "счёт",
                    "role": "роль",
                    "risk_score": "риск",
                    "risk_level": "уровень",
                    "reason_text": "причины",
                    "n_tx": "операций",
                },
            )
        )

    chain_accounts = [acc for chain in payload["chains"] for acc in chain["accounts"]]
    ranked = payload["accounts"]["account"].tolist()
    default_focus = None
    if payload["chains"]:
        path = payload["chains"][0]["accounts"]
        default_focus = path[1] if len(path) > 1 else path[0]
    accounts = list(dict.fromkeys(([default_focus] if default_focus else []) + chain_accounts + ranked))

    if view == "Граф":
        st.subheader("4. Граф связей")
        if st.session_state.get("graph_account") not in accounts:
            st.session_state.graph_account = accounts[0] if accounts else None
        focus = st.selectbox("Счёт", accounts, key="graph_account")
        with st.container(horizontal=True, vertical_alignment="bottom", key="hops_row"):
            hops = st.radio("Соседи", [1, 2], horizontal=True, index=1)
            hops_help_open = st.session_state.get("help_hops", False)
            st.button(
                "Скрыть пояснение" if hops_help_open else "Что это значит?",
                key="help_hops_btn",
                icon=":material/help:",
                on_click=toggle_flag,
                args=("help_hops",),
            )
        render_chart_help(
            "help_hops",
            [
                ("Соседи: 1", "На графе видны только счета, с которыми у выбранного счёта были прямые переводы."),
                ("Соседи: 2", "Видны прямые соседи и счета, с которыми переводили деньги они сами, то есть связи на два шага."),
                ("Схема", "Если выбранный счёт входит в цепочку или разбиение, схема показывается целиком, а вокруг остаются только ближайшие и самые рискованные соседи."),
            ],
        )
        if focus:
            acc_row = payload["accounts"][payload["accounts"]["account"] == focus].iloc[0]
            st.write(
                f"Счёт **{focus}**: роль {acc_row.role}, риск {int(acc_row.risk_score)} ({acc_row.risk_level}). "
                f"{'; '.join(reason for reason in acc_row.reasons if not str(reason).startswith('роль счёта:'))}"
            )
            picked = st.session_state.get("graph_chain")
            related_chain = chain_for_account(payload["chains"], focus, picked)
            related_split = split_for_account(payload.get("splits") or [], focus)
            if related_split and related_chain and picked in related_split["tx_ids"]:
                related_chain = None
            if related_split and not related_chain:
                st.markdown("**Разбиение, в котором участвует этот счёт**")
                render_split_card(related_split, payload["splits"].index(related_split) + 1, "focussplit", False)
            if related_chain:
                st.markdown("**Цепочка, в которой стоит этот счёт**")
                related_no = payload["chains"].index(related_chain) + 1
                with chain_box("focus", related_no):
                    render_chain_head(related_no, " → ".join(related_chain["accounts"]), f'Операции: {", ".join(related_chain["tx_ids"])}.')
                    render_chain_path(related_chain, payload.get("roles", {}), focus)
            group = community_of(payload["communities"], focus)
            if group:
                st.caption(
                    f"Сообщество {group['community_id']}: {group['size']} счетов, "
                    f"из них с высоким риском {group['high_risk_count']}."
                )
            try:
                scheme = chain_scheme(related_chain) if related_chain else (
                    split_scheme(related_split) if related_split else None
                )
                if scheme:
                    scores = dict(zip(payload["accounts"]["account"], payload["accounts"]["risk_score"]))
                    sub, hidden = scheme_subgraph(payload["graph"], focus, scheme, hops=hops, scores=scores)
                    note = "Схема этого счёта показана целиком и по порядку движения денег. На стрелках — суммы в ₸."
                    if hidden:
                        note += f" Вокруг оставлены ближайшие и самые рискованные соседи, ещё {hidden} скрыто."
                    st.caption(note)
                else:
                    sub = ego_subgraph(payload["graph"], focus, hops=hops)
                if sub.number_of_nodes() > 25:
                    st.caption(
                        f"На {hops} шагах вокруг счёта {sub.number_of_nodes()} узлов, граф плотный. "
                        "Оранжевые стрелки — цепочка посредников. Для спокойного просмотра можно выбрать 1 шаг."
                    )
                chain_edges = {
                    (chain["accounts"][i], chain["accounts"][i + 1])
                    for chain in payload["chains"]
                    for i in range(len(chain["accounts"]) - 1)
                }
                st.caption(
                    "Оранжевый — выбранный счёт, красный — высокий риск, жёлтый — средний риск, "
                    "оранжевая стрелка — цепочка посредников, голубая — разбиение и сбор. "
                    "Роли участников схемы подписаны под счетами, остальные видны при наведении."
                )
                split_edges = {
                    (src, dst) for event in payload.get("splits") or [] for src, dst, _ in event.get("edges", [])
                }
                fig = plot_ego_graph(
                    sub,
                    payload["accounts"],
                    focus,
                    set(chain_accounts),
                    chain_edges,
                    payload.get("roles", {}),
                    scheme=scheme,
                    split_edges=split_edges,
                )
                show_chart(fig)
                with st.container(horizontal=True, key="graph_tools"):
                    st.download_button(
                        "Скачать этот граф",
                        data=lambda: fig.to_html(include_plotlyjs=True, full_html=True, config={"displaylogo": False}),
                        file_name=f"graph_{focus}.html",
                        mime="text/html",
                        icon=":material/download:",
                        key="dl_graph_html",
                        on_click="ignore",
                        help="Интерактивный граф. Открывается в любом браузере без интернета.",
                    )
                    st.download_button(
                        "Скачать связи этого графа",
                        data=build_graph_links(sub, payload),
                        file_name=f"graph_{focus}_links.csv",
                        mime="text/csv",
                        icon=":material/table:",
                        key="dl_graph_links",
                        on_click="ignore",
                    )
            except KeyError:
                st.warning("У этого счёта нет связей в графе.")

        st.subheader("Найденные цепочки посредников")
        st.caption(
            "Свои признаки: цепочка с уменьшением суммы, круговой возврат и разбиение с повторным сбором. "
            "Так видно, что посредник почти сразу пересылает деньги дальше и оставляет себе небольшую часть."
        )
        if not payload["chains"]:
            st.write("Цепочки с уменьшением суммы на каждом шаге не найдены.")
        for i, chain in enumerate(payload["chains"], start=1):
            path = " → ".join(chain["accounts"])
            atm = " Конец цепочки — банкомат." if chain["ends_at_atm"] else ""
            kind = " Круговой возврат." if chain["accounts"][0] == chain["accounts"][-1] else ""
            focus_chain = chain["accounts"][1] if len(chain["accounts"]) > 1 else chain["accounts"][0]
            with chain_box("graph", i):
                render_chain_head(i, path, f'{chain_summary(chain)}. Операции: {", ".join(chain["tx_ids"])}.{atm}{kind}')
                render_chain_path(chain, payload.get("roles", {}))
                st.button(
                    f"Показать цепочку {i} на графе",
                    key=f"graph_chain_{i}",
                    type="secondary",
                    on_click=go_to,
                    kwargs={"view": "Граф", "account": focus_chain, "tx_id": chain["tx_ids"][0]},
                )

        if payload.get("splits"):
            st.subheader("Разбиение и повторный сбор")
            st.caption("Свой признак: крупная сумма уходит частями и снова собирается на одном счёте.")
            for i, event in enumerate(payload["splits"], start=1):
                render_split_card(event, i, "split")

        st.subheader("Сообщества тесно связанных счетов")
        st.caption("Группы найдены алгоритмом Louvain. Это не доказательство сговора, а список счетов, которые стоит смотреть вместе.")
        if not payload["communities"]:
            st.write("Сообщества из трёх и более счетов не найдены.")
        else:
            show_table(
                pd.DataFrame(
                    [
                        {
                            "сообщество": item["community_id"],
                            "счетов": item["size"],
                            "высокий риск": item["high_risk_count"],
                            "макс. скор": item["max_score"],
                            "счета": ", ".join(item["accounts"][:12]) + ("…" if item["size"] > 12 else ""),
                        }
                        for item in payload["communities"][:12]
                    ]
                ),
                height=360,
            )

    if view == "Расследование":
        st.subheader("Расследование")
        st.caption("Дополнительные инструменты аналитика. Они не меняют официальный риск-скор.")
        if st.session_state.get("case_account") not in accounts:
            st.session_state.case_account = accounts[0] if accounts else None
        case_account = st.selectbox("Счёт для справки и отчёта", accounts, key="case_account")
        if case_account:
            acc_row = payload["accounts"][payload["accounts"]["account"] == case_account].iloc[0]
            render_explain_card(
                f"Счёт {case_account}",
                int(acc_row.risk_score),
                acc_row.risk_level,
                [
                    ("Роль", str(acc_row.role)),
                    ("Операций", str(int(acc_row.n_tx))),
                    ("Максимальный риск операции", str(int(acc_row.max_tx_score))),
                    ("Уровень", str(acc_row.risk_level)),
                ],
                list(acc_row.reasons),
                "Справка и отчёт ниже не меняют официальный риск-скор.",
            )
            related = payload["transactions"][
                (payload["transactions"]["sender_account"] == case_account)
                | (payload["transactions"]["receiver_account"] == case_account)
            ]
            show_table(
                labeled(
                    related[
                        ["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "risk_score", "reason_text"]
                    ],
                    {
                        "transaction_id": "операция",
                        "timestamp": "время",
                        "sender_account": "отправитель",
                        "receiver_account": "получатель",
                        "amount": "сумма",
                        "risk_score": "риск",
                        "reason_text": "причины",
                    },
                ),
                height=280,
            )
            with button_row("case"):
                st.download_button(
                    "Скачать отчёт по счёту",
                    data=build_account_report(case_account, payload),
                    file_name=f"report_{case_account}.csv",
                    mime="text/csv",
                    type="secondary",
                )
                explain_clicked = st.button("Объясни этот счёт", type="primary")
            if explain_clicked:
                with st.spinner("Собираю справку по уже посчитанным признакам..."):
                    text, source = explain_account(case_account, payload)
                st.session_state.brief_account = case_account
                st.session_state.brief_text = text
                st.session_state.brief_source = source

            if st.session_state.get("brief_account") == case_account and st.session_state.get("brief_text"):
                if st.session_state.get("brief_source") == "llm":
                    st.warning("Черновик ИИ-ассистента для аналитика. Это не решение и не обвинение.")
                else:
                    st.warning(
                        "Черновик справки без внешней модели: ключ недоступен или сервис не ответил. "
                        "Текст собран только из уже посчитанных признаков."
                    )
                st.write(st.session_state.brief_text)

        st.subheader("Очередь проверки")
        if st.session_state.review_marks:
            marked = payload["transactions"][
                payload["transactions"]["transaction_id"].isin(st.session_state.review_marks)
            ]
            show_table(
                labeled(
                    marked[["transaction_id", "sender_account", "receiver_account", "amount", "risk_score", "reason_text"]],
                    {
                        "transaction_id": "операция",
                        "sender_account": "отправитель",
                        "receiver_account": "получатель",
                        "amount": "сумма",
                        "risk_score": "риск",
                        "reason_text": "причины",
                    },
                ),
                height=220,
            )
        else:
            st.write("Пока ничего не отмечено. Отметить операцию можно на вкладке «Риски».")

        st.subheader("Связь с учебными крипто-переводами")
        st.caption(
            "Файл вымышленный. Связь ставится только если после операции в банкомате в течение 4 часов "
            "на кошелёк пришла почти та же сумма. Это гипотеза для проверки."
        )
        st.caption("Нужны колонки: wallet_from, wallet_to, amount, timestamp.")
        crypto_upload = st.file_uploader("CSV с крипто-переводами", type=["csv"], key="crypto_upload")
        crypto_demo = st.button("Открыть пример crypto_transfers.csv", type="secondary")
        if crypto_upload is not None:
            st.session_state.crypto_bytes = crypto_upload.getvalue()
            st.session_state.crypto_name = crypto_upload.name
        elif crypto_demo and DEMO_CRYPTO.exists():
            st.session_state.crypto_bytes = DEMO_CRYPTO.read_bytes()
            st.session_state.crypto_name = "crypto_transfers.csv"

        if "crypto_bytes" in st.session_state:
            try:
                crypto_df = load_crypto_transfers(BytesIO(st.session_state.crypto_bytes))
                links = find_bank_crypto_links(payload["raw"], crypto_df)
                st.write(
                    f"Файл **{st.session_state.crypto_name}**: {len(crypto_df)} переводов, "
                    f"возможных связей с банком: {len(links)}."
                )
                show_table(crypto_df, height=240)
                if links.empty:
                    st.write("Совпадений по сумме и времени не найдено.")
                else:
                    show_table(links, height=240)
            except DataError as exc:
                st.error(str(exc))
                st.session_state.pop("crypto_bytes", None)

        st.subheader("Бонус: метрики качества правил")
        st.caption(
            "Бонус опирается на уже посчитанный риск-скор. Он показывает, какие правила реально подняли операции до высокого риска."
        )
        tx = payload["transactions"]
        st.write(
            "В демо-файле нет колонки «мошенничество / норма», поэтому precision и recall по скрытой разметке жюри "
            "честно посчитать нельзя. Ниже видно, сколько операций нашло каждое правило и какие из них получили 70 и выше."
        )
        render_kpis(
            [
                ("Высокий риск", str(int((tx["risk_score"] >= 70).sum()))),
                ("Средний риск", str(int(((tx["risk_score"] >= 40) & (tx["risk_score"] < 70)).sum()))),
                ("Цепочки", str(len(payload["chains"]))),
                ("Сообщества", str(len(payload["communities"]))),
            ]
        )
        stats = payload.get("rule_stats") or []
        if stats:
            show_table(
                pd.DataFrame(
                    [
                        {
                            "правило": item["label"],
                            "своё": "да" if item["own"] else "нет",
                            "операций": item["n_tx"],
                            "из них высокий риск": item["n_high"],
                            "примеры": ", ".join(item["examples"]),
                        }
                        for item in stats
                    ]
                ),
                height=420,
            )
        own_hits = [item for item in stats if item["own"] and item["n_high"]]
        if own_hits:
            st.write("Свои признаки нашли операции с высоким риском:")
            for item in own_hits:
                st.write(f"- {item['label']}: {', '.join(item['examples'])}")
        st.caption(
            "Система может ошибаться: крупная обычная покупка похожа на аномалию, "
            "а аккуратная цепочка без уменьшения суммы может не попасть в список."
        )

    with st.expander("Ограничения и этика"):
        st.write(
            "Риск-скор не является основанием обвинять человека или замораживать деньги. "
            "Крупный обычный перевод, например покупка машины, может выглядеть подозрительно. "
            "Город, возраст счёта и канал не используются как единственная причина высокого риска. "
            "В проекте только вымышленные учебные данные."
        )


if __name__ == "__main__":
    main()
