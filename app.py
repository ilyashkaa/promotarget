from pathlib import Path
import math

import altair as alt
import pandas as pd
import streamlit as st

from inference import load_model, rank_customers
from simulator import simulate_customer


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
NAMES = {
    "cb_extended": "CatBoost - Расширенный набор",
    "cb_reduced": "CatBoost - Сокращённый набор",
    "cb_raw": "CatBoost - Исходные признаки",
    "lr_raw": "Логистическая регрессия - Исходные признаки",
    "lr_log": "Логистическая регрессия - Логарифмирование",
    "lr_log_reduced": "Логистическая регрессия - Сокращённый набор",
    "lr_log_extended": "Логистическая регрессия - Расширенный набор",
    "recency": "По давности покупки",
    "dummy": "Случайный отбор (базовый)",
}
FEATURE_NAMES = {
    "recency_days": "Дней с последней покупки",
    "customer_age_days": "Возраст клиента, дни",
    "total_orders": "Всего заказов",
    "total_purchase_days": "Всего покупательских дней",
    "total_gross_value": "Общая стоимость покупок",
    "avg_order_value": "Средний чек",
    "avg_days_between_purchases": "Средний интервал покупок",
    "frequency_30d": "Заказов за 30 дней",
    "frequency_90d": "Заказов за 90 дней",
    "purchase_days_90d": "Покупательских дней за 90 дней",
    "monetary_30d": "Стоимость покупок за 30 дней",
    "monetary_90d": "Стоимость покупок за 90 дней",
    "unique_products_90d": "Уникальных товаров за 90 дней",
    "quantity_90d": "Единиц товара за 90 дней",
    "has_repeat_purchase": "Есть повторные покупки",
    "recency_to_avg_gap": "Давность / средний интервал",
    "purchase_days_per_30d": "Покупательских дней в месяц",
}
ERRORS = {
    "The customer table is empty.": "Таблица клиентов пуста.",
    "Customer IDs must be positive integers.": "Идентификаторы клиентов должны быть положительными целыми числами.",
    "Duplicate customer IDs in this snapshot.": "В таблице есть повторяющиеся идентификаторы клиентов.",
    "Provide exactly one calendar snapshot date, without a time or timezone.": "Укажите одну общую дату среза без времени и часового пояса.",
    "Infinite feature values are not supported.": "Бесконечные значения признаков не допускаются.",
    "Only the average purchase interval may be missing.": "Пропуски допустимы только в среднем интервале покупок.",
    "Historical purchase features must be non-negative.": "Исторические признаки должны быть неотрицательными.",
    "Inconsistent customer history counts or dates.": "Количество покупок или даты в истории клиентов противоречат друг другу.",
    "Average purchase interval must be positive for repeat buyers and missing otherwise.": "Средний интервал должен быть положительным для повторных покупателей и пустым для остальных.",
    "Derived feature values are not finite.": "При расчёте дополнительных признаков получены бесконечные значения.",
}

st.set_page_config(page_title="PromoTarget — прогноз повторных покупок", page_icon="", layout="wide")


@st.cache_resource
def get_model():
    return load_model(ARTIFACTS)


@st.cache_data
def read_artifact(name):
    return pd.read_csv(ARTIFACTS / name)


@st.cache_data
def demo_ranking():
    cached_model, cached_metadata = get_model()
    return rank_customers(read_artifact("demo_features.csv"), cached_model, cached_metadata)


def importance_chart(frame, feature_column, value_column, axis_title):
    data = frame[[feature_column, value_column]].rename(
        columns={feature_column: "feature", value_column: "importance"}
    ).copy()
    data["feature"] = data["feature"].map(lambda x: FEATURE_NAMES.get(x, x))
    data = data.sort_values("importance", ascending=False)
    chart = alt.Chart(data).mark_bar(color="#38BDF8", cornerRadiusEnd=3).encode(
        x=alt.X(field="importance", type="quantitative", title=axis_title),
        y=alt.Y(field="feature", type="nominal", title=None,
                sort=data["feature"].tolist(), axis=alt.Axis(labelLimit=280)),
        tooltip=[
            alt.Tooltip(field="feature", type="nominal", title="Признак"),
            alt.Tooltip(field="importance", type="quantitative", title=axis_title, format=".3f"),
        ],
    ).properties(height=470)
    st.altair_chart(chart, use_container_width=True)


def input_error(exc):
    message = str(exc)
    if message in ERRORS:
        return ERRORS[message]
    if message.startswith("Missing columns: "):
        return "Отсутствуют обязательные столбцы: " + message.removeprefix("Missing columns: ")
    if message.endswith(" must contain integer counts."):
        column = message.removesuffix(" must contain integer counts.")
        return f"Столбец {column} должен содержать целые числа."
    return "Не удалось обработать файл. Проверьте формат CSV, даты и числовые значения."


def count_text(value):
    return f"{value:,}".replace(",", " ")


model, metadata = get_model()
selected = metadata["selected_model"]
test_metrics = read_artifact("test_metrics.csv").set_index("model")
result = test_metrics.loc[selected]

st.title("PromoTarget")
st.caption("Анализ клиентов - Прогноз повторной покупки на 30 дней")
a, b, c, d = st.columns(4)
a.metric("ROC-AUC (тест)", f"{result.roc_auc:.3f}")
b.metric("Average Precision (AP)", f"{result.average_precision:.3f}")
c.metric("Precision@20%", f"{result.mean_monthly_precision_at_20:.2%}")
d.metric("Lift@20%", f"{result.mean_monthly_lift_at_20:.2f}×")

campaign, simulator, evaluation, methodology = st.tabs(["Подбор аудитории", "Симулятор клиента", "Оценка моделей", "Методология"])

with campaign:
    controls, panel = st.columns([1, 3], gap="large")
    with controls:
        st.subheader("Настройки кампании")
        uploaded = st.file_uploader("Загрузить CSV с признаками клиентов", type="csv")
        share = st.slider("Доля целевой аудитории (%)", 1, 100, 20)
        st.download_button("Скачать пример CSV", read_artifact("demo_features.csv").to_csv(index=False), "demo_features.csv", "text/csv")
    try:
        frame = pd.read_csv(uploaded) if uploaded is not None else read_artifact("demo_features.csv")
        ranked = rank_customers(frame, model, metadata) if uploaded is not None else demo_ranking()
    except (ValueError, TypeError, OverflowError, AttributeError, pd.errors.ParserError) as exc:
        with panel:
            st.error(input_error(exc))
            with st.expander("Технические подробности"):
                st.code(str(exc), language=None)
    else:
        n = math.ceil(len(ranked) * share / 100)
        audience = ranked.head(n)
        with panel:
            st.subheader("Целевая аудитория")
            a, b, c = st.columns(3)
            a.metric("Всего клиентов", count_text(len(ranked)))
            b.metric("Выбрано клиентов", count_text(n))
            c.metric("Средняя вероятность покупки", f"{audience.purchase_probability.mean():.1%}")
            st.progress(n / len(ranked), text=f"Выбрано {count_text(n)} из {count_text(len(ranked))} клиентов")
            bins = pd.cut(ranked.purchase_probability, bins=[i / 10 for i in range(11)], include_lowest=True)
            hist = bins.value_counts(sort=False)
            labels = [f"{i * 10}–{(i + 1) * 10}%" for i in range(10)]
            distribution = pd.DataFrame({"score_range": labels, "customers": hist.to_numpy()})
            st.subheader("Распределение вероятностей покупки")
            chart = alt.Chart(distribution).mark_bar(color="#38BDF8").encode(
                x=alt.X(field="score_range", type="nominal", sort=labels, title="Вероятность покупки"),
                y=alt.Y(field="customers", type="quantitative", title="Количество клиентов"),
                tooltip=[alt.Tooltip(field="score_range", type="nominal", title="Диапазон"),
                         alt.Tooltip(field="customers", type="quantitative", title="Клиентов")],
            )
            st.altair_chart(chart, use_container_width=True)
            st.subheader("Рейтинг клиентов")
            cols = ["rank", "customer_id", "purchase_probability", "recency_days", "total_purchase_days", "monetary_90d"]
            st.dataframe(audience[cols], hide_index=True, use_container_width=True, column_config={
                "rank": "Место", "customer_id": st.column_config.NumberColumn("ID клиента", format="%d"),
                "purchase_probability": st.column_config.ProgressColumn("Вероятность покупки", format="%.3f", min_value=0, max_value=1),
                "recency_days": "Дней с последней покупки", "total_purchase_days": "Покупательских дней",
                "monetary_90d": st.column_config.NumberColumn("Покупки за 90 дней (£)", format="%.2f"),
            })
            st.download_button("Скачать целевую аудиторию", audience.to_csv(index=False), "promotarget_audience.csv", "text/csv", type="primary")

with simulator:
    st.subheader("Параметры клиента")
    controls, panel = st.columns([1, 2], gap="large")
    with controls:
        st.markdown("**История покупок**")
        recency = st.slider("Последняя покупка, дней назад", 1, 360, 14, key="sim_recency")
        single = st.checkbox("Только один покупательский день", key="sim_single")
        span_input = st.slider("Период между первой и последней покупкой, дней", 1, 340, 180, key="sim_span", disabled=single)
        interval = st.slider("Желаемый средний интервал, дней", 1, 120, 20, key="sim_interval", disabled=single,
                             help="По этому интервалу рассчитывается число покупательских дней. Фактический интервал может немного отличаться.")
        pattern_name = st.selectbox("Характер покупок", ["Равномерный", "Чаще в последнее время", "Реже в последнее время"], key="sim_pattern", disabled=single)
        pattern = {"Равномерный": 1.0, "Чаще в последнее время": 2.5, "Реже в последнее время": 0.4}[pattern_name]
        st.markdown("**Содержимое заказа**")
        orders_per_day = st.slider("Заказов в покупательский день", 1, 3, 1, key="sim_orders")
        average_check = st.slider("Средний чек, £", 10, 2000, 250, step=10, key="sim_check")
        units_per_order = st.slider("Единиц товара в заказе", 1, 300, 40, key="sim_units")
        assortment = st.slider("Размер набора разных товаров", 1, 500, 30, key="sim_assortment",
                               help="Модель симуляции предполагает повторяющийся набор товаров. Число уникальных товаров за 90 дней не может превышать количество купленных единиц.")
        st.markdown("**Критерий отбора**")
        sim_share = st.slider("Размер целевой аудитории, %", 1, 100, 20, key="sim_share")
    reference = demo_ranking()
    raw_sim, history_sim = simulate_customer(
        reference.snapshot_date.iloc[0], recency, 0 if single else span_input,
        interval, pattern, orders_per_day, average_check, units_per_order, assortment,
    )
    scored = rank_customers(raw_sim, model, metadata).iloc[0]
    probability = float(scored.purchase_probability)
    scores = reference.purchase_probability
    boundary = float(scores.iloc[math.ceil(len(scores) * sim_share / 100) - 1])
    percentile = float((scores < probability).mean())
    with panel:
        st.markdown("**Прогноз модели на следующие 30 дней**")
        a, b, c = st.columns(3)
        a.metric("Вероятность покупки", f"{probability:.1%}")
        b.metric("Порог отбора в демо", f"{boundary:.1%}", f"{(probability - boundary)*100:+.1f} п.п. к порогу", delta_color="off")
        c.metric("Доля клиентов с меньшим прогнозом", f"{percentile:.1%}")
        st.progress(probability, text=f"Прогноз: {probability:.1%}")
        if probability > boundary:
            st.success(f"Клиент выше порога отбора в топ {sim_share}% исторической аудитории.")
        elif probability < boundary:
            st.info(f"Клиент ниже порога отбора в топ {sim_share}% исторической аудитории.")
        else:
            st.info("Прогноз равен порогу отбора. При равных оценках место в рейтинге зависит от разрешения совпадений.")
        a, b, c = st.columns(3)
        a.metric("Покупательских дней", int(scored.total_purchase_days))
        b.metric("Заказов за 90 дней", int(scored.frequency_90d))
        gap = scored.avg_days_between_purchases
        c.metric("Средний интервал", "—" if pd.isna(gap) else f"{gap:.1f} дн.")
        history_chart = alt.Chart(history_sim).mark_bar(color="#38BDF8", size=5).encode(
            x=alt.X(field="purchase_date", type="temporal", title="Дата покупки", axis=alt.Axis(format="%d.%m.%y")),
            y=alt.Y(field="gross_value", type="quantitative", title="Сумма покупок за день, £"),
            tooltip=[alt.Tooltip(field="purchase_date", type="temporal", title="Дата", format="%d.%m.%Y"),
                     alt.Tooltip(field="days_ago", type="quantitative", title="Дней назад"),
                     alt.Tooltip(field="orders", type="quantitative", title="Заказов"),
                     alt.Tooltip(field="gross_value", type="quantitative", title="Сумма, £", format=".2f")],
        ).properties(height=220)
        st.altair_chart(history_chart, use_container_width=True)
        with st.expander("Все 17 признаков, переданных модели", expanded=False):
            values = [{"Признак": FEATURE_NAMES[f], "Значение": "Не определён" if pd.isna(scored[f]) else f"{scored[f]:,.3f}".rstrip("0").rstrip(".").replace(",", " ")} for f in metadata["features"]]
            st.dataframe(pd.DataFrame(values), hide_index=True, use_container_width=True)

with evaluation:
    st.subheader("Сравнение моделей")
    period = st.radio("Период оценки", ["validation", "test"], horizontal=True, index=1,
                      format_func=lambda x: {"validation": "Валидация", "test": "Тест"}[x])
    metrics = read_artifact(f"{period}_metrics.csv").set_index("model")
    columns = {"roc_auc": "ROC-AUC", "average_precision": "AP", "mean_monthly_precision_at_20": "Precision@20%", "mean_monthly_recall_at_20": "Recall@20%", "mean_monthly_lift_at_20": "Lift@20%"}
    table = metrics[list(columns)].rename(columns=columns, index=NAMES).round(4)
    st.dataframe(table.rename_axis("Модель"), use_container_width=True)
    st.caption("Модель выбрана по среднемесячной Precision@20% на валидации. При равенстве используется среднемесячная AP.")
    st.caption("Precision — доля покупателей среди выбранных клиентов; Recall — доля всех покупателей, попавших в выборку; Lift — отношение Precision к доле покупателей во всей аудитории.")
    monthly = read_artifact(f"{period}_monthly_metrics.csv")
    chosen = list(dict.fromkeys([selected, "cb_reduced", "cb_raw", "lr_raw", "recency"]))
    monthly = monthly.loc[monthly["model"].isin(chosen), ["snapshot_date", "model", "precision_at_20"]].copy()
    monthly["model"] = monthly["model"].map(NAMES)
    monthly["snapshot_date"] = pd.to_datetime(monthly["snapshot_date"])
    st.subheader("Качество отбора по месяцам")
    monthly_chart = alt.Chart(monthly).mark_line(point=True).encode(
        x=alt.X(field="snapshot_date", type="temporal", title="Дата среза", axis=alt.Axis(format="%m.%Y")),
        y=alt.Y(field="precision_at_20", type="quantitative", title="Precision@20%", axis=alt.Axis(format=".0%")),
        color=alt.Color(field="model", type="nominal", title="Модель", legend=alt.Legend(orient="bottom", columns=1),
                        scale=alt.Scale(domain=[NAMES[x] for x in chosen], range=["#38BDF8", "#A78BFA", "#2DD4BF", "#FBBF24", "#A1A1AA"][:len(chosen)])),
        tooltip=[alt.Tooltip(field="snapshot_date", type="temporal", title="Дата", format="%d.%m.%Y"),
                 alt.Tooltip(field="model", type="nominal", title="Модель"),
                 alt.Tooltip(field="precision_at_20", type="quantitative", title="Precision@20%", format=".2%")],
    )
    st.altair_chart(monthly_chart, use_container_width=True)
    st.subheader("Влияние размера аудитории на качество")
    fraction = st.radio("Доля аудитории при исторической оценке", [10, 20, 30], index=1, horizontal=True, format_func=lambda x: f"Топ {x}%")
    row = metrics.loc[selected]
    a, b, c = st.columns(3)
    a.metric("Точность (Precision)", f"{row[f'mean_monthly_precision_at_{fraction}']:.2%}")
    b.metric("Полнота (Recall)", f"{row[f'mean_monthly_recall_at_{fraction}']:.2%}")
    c.metric("Превосходство над случайным отбором (Lift)", f"{row[f'mean_monthly_lift_at_{fraction}']:.2f}×")
    st.caption("Средние значения по историческим месяцам, а не оценка эффекта будущей рекламной кампании.")
    st.subheader("Важность признаков")
    left, right = st.columns(2)
    with left:
        st.markdown("**Встроенная важность CatBoost**")
        imp = read_artifact("feature_importance.csv")
        importance_chart(imp, "Unnamed: 0" if "Unnamed: 0" in imp.columns else "feature",
                         "prediction_values_change", "Относительная важность, %")
        st.caption("Метод CatBoost PredictionValuesChange.")
    with right:
        st.markdown("**Важность при перемешивании**")
        perm = read_artifact("permutation_importance.csv")
        importance_chart(perm, "feature", "precision_drop_pp", "Снижение Precision@20%, п.п.")
        st.caption("Permutation Importance на валидации: пять перемешиваний внутри каждого месяца. Коррелирующие признаки ограничивают интерпретацию.")
    if period == "test":
        st.subheader("Результаты исторического отбора · Топ 20%")
        counts = read_artifact("test_campaign_counts.csv").rename(columns={
            "snapshot_date": "Дата среза", "TP": "Выбран и купил", "FP": "Выбран, не купил",
            "FN": "Не выбран, купил", "TN": "Не выбран, не купил",
        })
        st.dataframe(counts, hide_index=True, use_container_width=True)

with methodology:
    st.subheader("От транзакций к рейтингу клиентов")
    st.markdown("""
- **Данные:** UCI Online Retail II, декабрь 2009 — декабрь 2011 года; 788 499 валидных товарных строк после устранения межлистовых дубликатов и фильтрации.
- **Объект наблюдения:** существующий клиент на дату ежемесячного среза; 77 968 наблюдений, 18 срезов.
- **Целевая переменная:** хотя бы одна валидная покупка за 30 календарных дней начиная с даты среза. Признаки рассчитываются исключительно по предшествующей истории.
- **Признаки:** 14 исторических RFM-признаков и характеристик покупательского поведения, дополненных тремя детерминированными преобразованиями.
- **Разделение:** обучение — июнь 2010 – май 2011; валидация — июнь–август 2011; тест — сентябрь–ноябрь 2011.
- **Эксперименты:** исходный, преобразованный, сокращённый и расширенный наборы признаков; логистическая регрессия и CatBoost в сравнении с базовыми подходами.
- **Итоговая модель:** CatBoost с расширенным набором, выбрана на валидации; 191 дерево и 17 признаков.
    """)
    st.subheader("Дополнительные признаки")
    st.markdown("""
- `has_repeat_purchase` — была ли покупка более чем в один календарный день.
- `recency_to_avg_gap` — отношение давности покупки к среднему интервалу между покупками.
- `purchase_days_per_30d` — количество покупательских дней в пересчёте на 30 дней истории.
    """)
    st.code("has_repeat_purchase = int(total_purchase_days > 1)\nrecency_to_avg_gap = recency_days / avg_days_between_purchases\npurchase_days_per_30d = 30 * total_purchase_days / max(customer_age_days, 30)", language="python")
    st.subheader("Ограничения модели")
    st.markdown("""
- Вероятность покупки не равна uplift: модель не оценивает дополнительные покупки, вызванные рекламной акцией.
- Исторический тестовый период уже исследовался в первой версии проекта; финальная оценка не является новой полностью независимой проверкой.
- Статистическая значимость небольших различий между конфигурациями не проверялась.
- Вероятности не проходили отдельную калибровку; в других периодах доля покупателей может измениться.
- CSV должен содержать заранее рассчитанные признаки, а не сырые транзакции. Приложение не обучает и не обновляет модель.
    """)
    st.markdown("**Обязательные столбцы входного CSV**")
    required = ["customer_id", "snapshot_date", *metadata["raw_features"]]
    descriptions = {"customer_id": "Идентификатор клиента", "snapshot_date": "Дата среза", **FEATURE_NAMES}
    st.dataframe(pd.DataFrame({"Столбец CSV": required, "Описание": [descriptions[x] for x in required]}), hide_index=True, use_container_width=True)
