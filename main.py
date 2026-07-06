import difflib

import pandas as pd
import plotly.express as px
import streamlit as st

# =========================================================
# Page Settings
# =========================================================
st.set_page_config(page_title="📚 BookScout Dashboard", layout="wide", page_icon="📚")

# Minimal custom CSS — just tightens spacing and gives metric cards a subtle border
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(120, 120, 120, 0.06);
        border: 1px solid rgba(120, 120, 120, 0.15);
        border-radius: 10px;
        padding: 12px 16px;
    }
    .book-card {
        border: 1px solid rgba(120, 120, 120, 0.18);
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
        background-color: rgba(120, 120, 120, 0.03);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CHART_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(size=13),
    title_font=dict(size=17),
    margin=dict(t=60, b=30, l=10, r=10),
)
PALETTE = px.colors.qualitative.Set2


# =========================================================
# Data Loading & Cleaning
# =========================================================
@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv("books_with_ai.csv")

    data["Price"] = (
        data["Price"].astype(str).str.replace("£", "", regex=False)
        .str.replace(",", "", regex=False).str.strip()
    )
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data["Rating"] = pd.to_numeric(data["Rating"], errors="coerce")

    text_cols = ["Title", "genre", "difficulty", "Availability",
                 "target_reader", "ai_summary", "Description", "Link"]
    for col in text_cols:
        if col in data.columns:
            data[col] = data[col].fillna("").astype(str).str.strip()

    return data


# =========================================================
# Search: relevance scoring with partial + fuzzy matching
# =========================================================
def _relevance_score(row: pd.Series, query_lower: str, query_words: list[str]) -> float:
    """Higher score = better match. Combines exact substring, partial keyword,
    and fuzzy (typo-tolerant) matching across Title, Description, and Genre."""
    title = row["Title"].lower()
    desc = row["Description"].lower()
    genre = row["genre"].lower()

    score = 0.0

    # Strong signal: the whole query appears somewhere
    if query_lower in title:
        score += 100
    if query_lower in genre:
        score += 30
    if query_lower in desc:
        score += 20

    title_words = title.split()

    for qw in query_words:
        if len(qw) < 2:
            continue
        if any(qw in tw for tw in title_words):          # partial keyword match
            score += 15
        else:
            close = difflib.get_close_matches(qw, title_words, n=1, cutoff=0.75)
            if close:                                     # fuzzy / typo tolerance
                score += 8
        if qw in genre:
            score += 5
        if qw in desc:
            score += 3

    return score


def search_books(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Return matching rows sorted by relevance (best match first)."""
    query = query.strip().lower()
    if not query:
        return df

    query_words = [w for w in query.split() if w]
    scored = df.copy()
    scored["_relevance"] = scored.apply(
        lambda r: _relevance_score(r, query, query_words), axis=1
    )
    matches = scored[scored["_relevance"] > 0]
    return matches.sort_values(["_relevance", "Rating"], ascending=[False, False])


# =========================================================
# Filters (sidebar) — only the ones that genuinely help
# =========================================================
def render_sidebar_filters(df: pd.DataFrame) -> dict:
    st.sidebar.header("🔧 Filters")

    genre_options = sorted({g for g in df["genre"].tolist() if g})
    genre = st.sidebar.multiselect("Genre", options=genre_options, key="genre_filter")

    min_rating, max_rating = float(df["Rating"].min(skipna=True) or 0), float(df["Rating"].max(skipna=True) or 5)
    rating_range = st.sidebar.slider(
        "⭐ Rating range", min_value=min_rating, max_value=max_rating,
        value=(min_rating, max_rating), step=0.5, key="rating_filter",
    )

    price_min, price_max = float(df["Price"].min(skipna=True) or 0), float(df["Price"].max(skipna=True) or 100)
    price_range = st.sidebar.slider(
        "💰 Price range (£)", min_value=price_min, max_value=price_max,
        value=(price_min, price_max), key="price_filter",
    )

    sort_by = st.sidebar.selectbox(
        "↕️ Sort by",
        ["Relevance", "Rating: High to Low", "Price: Low to High", "Price: High to Low"],
        key="sort_by",
    )

    if st.sidebar.button("↺ Reset all filters", use_container_width=True):
        for k in ["genre_filter", "rating_filter", "price_filter", "sort_by", "search_box"]:
            st.session_state.pop(k, None)
        st.rerun()

    return {"genre": genre, "rating_range": rating_range, "price_range": price_range, "sort_by": sort_by}


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    out = df.copy()
    if filters["genre"]:
        out = out[out["genre"].isin(filters["genre"])]

    lo, hi = filters["rating_range"]
    out = out[out["Rating"].between(lo, hi) | out["Rating"].isna()]

    lo, hi = filters["price_range"]
    out = out[out["Price"].between(lo, hi) | out["Price"].isna()]

    if filters["sort_by"] == "Rating: High to Low":
        out = out.sort_values("Rating", ascending=False)
    elif filters["sort_by"] == "Price: Low to High":
        out = out.sort_values("Price", ascending=True)
    elif filters["sort_by"] == "Price: High to Low":
        out = out.sort_values("Price", ascending=False)

    return out


# =========================================================
# UI building blocks
# =========================================================
def render_metrics(df: pd.DataFrame):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📚 Total Books", len(df))
    c2.metric("⭐ Avg Rating", round(df["Rating"].mean(), 2) if len(df) else "—")
    c3.metric("💰 Avg Price", f"£{df['Price'].mean():.2f}" if len(df) else "£0.00")
    in_stock = df["Availability"].str.contains("In stock", case=False, na=False).sum()
    c4.metric("✅ In Stock", int(in_stock))


def render_book_card(row: pd.Series):
    with st.container():
        st.markdown('<div class="book-card">', unsafe_allow_html=True)
        st.markdown(f"### {row['Title']}")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Price:**", f"£{row['Price']:.2f}" if pd.notna(row["Price"]) else "N/A")
            st.write("**Rating:**", row["Rating"] if pd.notna(row["Rating"]) else "N/A")
            st.write("**Genre:**", row["genre"] or "—")
            st.write("**Difficulty:**", row["difficulty"] or "—")
        with c2:
            st.write("**Target Reader:**", row["target_reader"] or "—")
            st.write("**AI Summary:**")
            st.write(row["ai_summary"] or "—")
        if row["Description"]:
            with st.expander("Full description"):
                st.write(row["Description"])
        if row["Link"]:
            st.link_button("Open Product Page 🔗", row["Link"])
        st.markdown("</div>", unsafe_allow_html=True)


def render_search_tab(df: pd.DataFrame):
    st.subheader("🔍 Find a book")

    col_search, col_clear = st.columns([5, 1])
    with col_search:
        query = st.text_input(
            "Search by title, description, or genre — typos are okay",
            key="search_box",
            placeholder="e.g. harry potter, sci-fi, machine lerning",
            label_visibility="collapsed",
        )
    with col_clear:
        if st.button("✖ Clear", use_container_width=True):
            st.session_state["search_box"] = ""
            st.rerun()

    if not query:
        st.info("Start typing above to search across title, description, and genre — results rank by relevance.")
        return

    results = search_books(df, query)

    if results.empty:
        st.warning(f"No books found matching **'{query}'**. Try a shorter query or check your filters in the sidebar.")
        return

    st.success(f"Found **{len(results)}** matching book(s), sorted by relevance.")
    max_show = 20
    for _, row in results.head(max_show).iterrows():
        render_book_card(row)
    if len(results) > max_show:
        st.caption(f"Showing top {max_show} of {len(results)} matches. Refine your search to narrow it down.")


def render_analytics_tab(df: pd.DataFrame):
    if df.empty:
        st.info("No books match the current filters — adjust filters in the sidebar to see analytics.")
        return

    with st.spinner("Building charts..."):
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df, x="Rating", nbins=10, title="Ratings Distribution",
                                color_discrete_sequence=[PALETTE[0]], text_auto=True)
            fig.update_layout(**CHART_LAYOUT, bargap=0.15)
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            genre_count = df["genre"].value_counts().reset_index()
            genre_count.columns = ["Genre", "Count"]
            genre_count = genre_count.sort_values("Count", ascending=True).tail(12)
            fig2 = px.bar(genre_count, x="Count", y="Genre", orientation="h",
                          title="Top Genres by Number of Books", color="Count",
                          color_continuous_scale="Tealgrn", text="Count")
            fig2.update_layout(**CHART_LAYOUT, coloraxis_showscale=False)
            fig2.update_traces(textposition="outside")
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            diff_count = df["difficulty"].value_counts().reset_index()
            diff_count.columns = ["Difficulty", "Count"]
            fig3 = px.pie(diff_count, names="Difficulty", values="Count", title="Reader Level Split",
                          color_discrete_sequence=PALETTE, hole=0.45)
            fig3.update_layout(**CHART_LAYOUT)
            fig3.update_traces(textinfo="percent+label")
            st.plotly_chart(fig3, use_container_width=True)

        with col4:
            price_by_genre = (
                df.groupby("genre")["Price"].mean().reset_index()
                .sort_values("Price", ascending=False).head(12)
            )
            fig4 = px.bar(price_by_genre, x="genre", y="Price", title="Average Price by Genre (Top 12)",
                          color="Price", color_continuous_scale="Sunset", text_auto=".2f")
            fig4.update_layout(**CHART_LAYOUT, coloraxis_showscale=False, xaxis_title="", yaxis_title="Avg Price (£)")
            fig4.update_traces(textposition="outside")
            st.plotly_chart(fig4, use_container_width=True)


def render_table_tab(df: pd.DataFrame):
    if df.empty:
        st.info("No books match the current filters.")
        return

    table_choice = st.radio(
        "Rows to display", ["First 20 books", "All books"], horizontal=True, key="table_size_choice",
    )
    table_df = df.head(20) if table_choice == "First 20 books" else df

    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        column_config={"Link": st.column_config.LinkColumn("Product Link", display_text="Open 🔗")},
    )

    st.subheader("⬇ Download")
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.download_button("Download filtered results (all rows)", df.to_csv(index=False).encode("utf-8"),
                            "books_filtered.csv", "text/csv", use_container_width=True)
    with dcol2:
        st.download_button("Download table shown above", table_df.to_csv(index=False).encode("utf-8"),
                            "books_table.csv", "text/csv", use_container_width=True)


# =========================================================
# Main
# =========================================================
def main():
    st.title("📚 BookScout Dashboard")
    st.caption("Book Scraping + AI Enrichment Dashboard")

    with st.spinner("Loading book data..."):
        df = load_data()

    filters = render_sidebar_filters(df)
    filtered_df = apply_filters(df, filters)

    render_metrics(filtered_df)
    st.divider()

    tab_search, tab_analytics, tab_table = st.tabs(["🔍 Search & Discover", "📊 Analytics", "📋 Full Catalog"])
    with tab_search:
        render_search_tab(filtered_df)
    with tab_analytics:
        render_analytics_tab(filtered_df)
    with tab_table:
        render_table_tab(filtered_df)


if __name__ == "__main__":
    main()