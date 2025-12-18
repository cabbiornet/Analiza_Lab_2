import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
import streamlit as st
import os


# Настройка ресурсов NLTK
@st.cache_resource
def load_nltk_resources():
    try:
        nltk.download('stopwords')
        return set(stopwords.words('english'))
    except:
        return set()


stop_words = load_nltk_resources()


# --- 1. ЛОГИКА ОБРАБОТКИ ДАННЫХ ---

def preprocess_data(df):
    # 0. ИСПРАВЛЕНИЕ ЗАГОЛОВКОВ
    if 'country' not in df.columns.str.strip().str.lower():
        found_header = False
        for i in range(5):
            row_values = df.iloc[i].astype(str).str.strip().str.lower().tolist()
            if 'country' in row_values:
                df.columns = df.iloc[i]
                df = df[i + 1:].copy()
                found_header = True
                break

    # 1. Стандартизация названий
    df.columns = df.columns.astype(str).str.strip().str.lower()

    # 2. Удаление дубликатов
    df = df.drop_duplicates()

    # 3. Числовые пропуски и типы
    num_cols = ['price', 'points', 'alcohol']
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())

    # 4. Текстовые пропуски
    df = df.fillna('Unknown')

    # 5. Расчет индекса "цена/качество" (Требование 1.Transformari)
    if 'price' in df.columns and 'points' in df.columns:
        df['price_quality_ratio'] = df['points'] / df['price'].replace(0, np.nan)

    return df


# --- 2. ИНТЕРФЕЙС ПРИЛОЖЕНИЯ ---

def main():
    st.set_page_config(page_title="Wine Analysis Lab 2", layout="wide")
    st.title("🍷 Лабораторная работа №2: Анализ вин")

    # Авто-поиск файла
    local_files = [f for f in os.listdir('.') if f.endswith(('.xlsx', '.csv')) and 'wine' in f.lower()]
    default_path = local_files[0] if local_files else None

    # --- ЗАГРУЗКА ДАННЫХ ---
    st.sidebar.header("📁 Данные")
    uploaded_file = st.sidebar.file_uploader("Загрузить файл", type=['csv', 'xlsx'])

    df_raw = None
    try:
        if uploaded_file:
            if uploaded_file.name.endswith('.csv'):
                df_raw = pd.read_csv(uploaded_file)
            else:
                df_raw = pd.read_excel(uploaded_file)
        elif default_path:
            if default_path.endswith('.csv'):
                df_raw = pd.read_csv(default_path)
            else:
                df_raw = pd.read_excel(default_path)
                st.sidebar.info(f"Файл: {default_path}")
    except Exception as e:
        st.error(f"Ошибка чтения: {e}")
        st.stop()

    if df_raw is None:
        st.warning("Загрузите файл для начала работы.")
        st.stop()

    df = preprocess_data(df_raw)

    # Проверка структуры
    required_cols = ['country', 'price', 'points', 'description']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"Нет колонок: {', '.join(missing)}")
        st.stop()

    # --- ФИЛЬТРЫ (Требование 5.Aplicatie) ---
    st.sidebar.header("🔍 Фильтры")

    # Страны
    countries_list = sorted(df['country'].dropna().unique().astype(str))
    selected_countries = st.sidebar.multiselect("Страны", options=countries_list,
                                                default=countries_list[:3] if len(countries_list) > 0 else None)

    # Цена
    min_p, max_p = float(df['price'].min()), float(df['price'].max())
    if min_p == max_p: max_p += 1
    price_range = st.sidebar.slider("Цена ($)", min_p, max_p, (min_p, max_p))

    # Фильтр: Соотношение Цена/Качество (Специфическое требование)
    if 'price_quality_ratio' in df.columns:
        min_r, max_r = float(df['price_quality_ratio'].min()), float(df['price_quality_ratio'].max())
        pq_filter = st.sidebar.slider("Индекс Цена/Качество (Points/$)", min_r, max_r, (min_r, max_r))
    else:
        pq_filter = (0, 100)

    # Применение фильтров
    mask = (df['country'].isin(selected_countries)) & \
           (df['price'].between(price_range[0], price_range[1]))

    if 'price_quality_ratio' in df.columns:
        mask = mask & (df['price_quality_ratio'].between(pq_filter[0], pq_filter[1]))

    filtered_df = df[mask]

    # --- ВКЛАДКИ ---
    tab_overview, tab_text, tab_stat, tab_viz = st.tabs(["📋 Обзор", "📝 Текст и Поиск", "🧬 Корреляции", "📊 Графики"])

    with tab_overview:
        c1, c2, c3 = st.columns(3)
        c1.metric("Всего вин", len(filtered_df))
        c2.metric("Ср. Рейтинг", f"{filtered_df['points'].mean():.1f}" if not filtered_df.empty else 0)
        c3.metric("Ср. Цена", f"${filtered_df['price'].mean():.1f}" if not filtered_df.empty else 0)
        st.dataframe(filtered_df.head(10))

    with tab_text:
        st.subheader("Анализ и Поиск (Требование 2 & 5)")

        # 1. Поиск (Требование 5.Aplicatie - Căutarea vinurilor)
        search_query = st.text_input("🔍 Найти вино по описанию (например: 'tobacco', 'cherry'):")

        if search_query:
            search_res = filtered_df[filtered_df['description'].astype(str).str.contains(search_query, case=False)]
            st.write(f"Найдено: {len(search_res)}")
            st.dataframe(search_res[['title', 'points', 'price', 'description']].head())

        # 2. Статистика текста (Требование 2.Analiza Textului)
        if not filtered_df.empty:
            avg_len = filtered_df['description'].astype(str).str.len().mean()
            avg_words = filtered_df['description'].astype(str).str.split().str.len().mean()
            st.info(f"Средняя длина описания: **{avg_len:.0f}** символов | **{avg_words:.0f}** слов")

            if st.checkbox("Показать WordCloud"):
                text_block = " ".join(filtered_df['description'].astype(str)).lower()
                clean_text = " ".join([w for w in text_block.split() if w not in stop_words and len(w) > 3])
                if clean_text:
                    wc = WordCloud(width=800, height=300, background_color='white').generate(clean_text)
                    st.image(wc.to_array())

    with tab_stat:
        st.subheader("Матрица корреляций (Требование 3)")
        num_df = filtered_df.select_dtypes(include=[np.number])
        if not num_df.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', ax=ax)
            st.pyplot(fig)
            st.caption("Показывает зависимость между Ценой, Баллами и Алкоголем.")

    with tab_viz:
        st.subheader("Визуализации (Требование 4)")
        if not filtered_df.empty:
            col1, col2 = st.columns(2)

            # 1. Гистограмма (Distribuția punctajelor)
            with col1:
                st.write("**1. Распределение баллов (Histogram)**")
                fig1, ax1 = plt.subplots()
                sns.histplot(filtered_df['points'], bins=15, kde=True, ax=ax1, color='purple')
                st.pyplot(fig1)

            # 2. Scatter Plot (Interactive, colored by Category)
            with col2:
                st.write("**2. Цена vs Баллы (по Категориям)**")
                hue_col = 'category' if 'category' in filtered_df.columns else 'country'
                fig2, ax2 = plt.subplots()
                sns.scatterplot(data=filtered_df, x='points', y='price', hue=hue_col, ax=ax2)
                st.pyplot(fig2)

            col3, col4 = st.columns(2)

            # 3. Bar Plot (Prețurile medii pe țară)
            with col3:
                st.write("**3. Средняя цена по странам (Bar Plot)**")
                avg_price = filtered_df.groupby('country')['price'].mean().sort_values(ascending=False).head(10)
                fig3, ax3 = plt.subplots()
                avg_price.plot(kind='bar', ax=ax3, color='skyblue')
                ax3.set_ylabel("USD")
                st.pyplot(fig3)

            # 4. Stacked Bar Chart (Distribuția vinurilor după categorii și regiuni)
            with col4:
                st.write("**4. Топ регионов по категориям (Stacked Bar)**")
                if 'province' in filtered_df.columns and 'category' in filtered_df.columns:
                    # Берем топ-5 провинций, чтобы график не был перегружен
                    top_prov = filtered_df['province'].value_counts().nlargest(5).index
                    subset = filtered_df[filtered_df['province'].isin(top_prov)]

                    pivot_table = pd.crosstab(subset['province'], subset['category'])
                    fig4, ax4 = plt.subplots()
                    pivot_table.plot(kind='bar', stacked=True, ax=ax4)
                    st.pyplot(fig4)
                else:
                    st.warning("Недостаточно данных для Stacked Bar Chart")


if __name__ == "__main__":
    main()