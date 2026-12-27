import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION AND COLORS
# --------------------------------------------------

st.set_page_config(
    page_title="Netflix Analytics Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

RED = "#E50914"
DEEP_RED = "#B20710"
DARK_RED = "#7D1118"
HIST_RED = "#D61A23"
BLACK = "#111111"
SIDEBAR = "#1c1c1c"
CARD = "#202020"
BORDER = "#393939"
MUTED = "#bdbdbd"
WHITE = "#ffffff"

sns.set_theme(
    style="darkgrid",
    rc={
        "figure.facecolor": CARD,
        "axes.facecolor": CARD,
        "savefig.facecolor": CARD,
        "axes.edgecolor": BORDER,
        "grid.color": BORDER,
        "text.color": WHITE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
    },
)


# --------------------------------------------------
# 2. CUSTOM UI STYLING
# --------------------------------------------------

CSS = f"""
<style>
.stApp {{ background-color: {BLACK}; color: {WHITE}; }}
[data-testid="stSidebar"] {{ background-color: {SIDEBAR}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.5rem; max-width: 1500px; }}
h2, h3 {{ color: {WHITE}; }}

.main-title {{ color: {RED}; font-size: 34px; font-weight: 800; letter-spacing: 1px; margin: 0; }}
.subtitle {{ color: {MUTED}; font-size: 15px; margin-bottom: 14px; }}

.hero {{
    position: relative; overflow: hidden; border-radius: 10px; border: 1px solid {BORDER};
    padding: 56px 44px 40px; min-height: 330px; margin-bottom: 14px;
    display: flex; flex-direction: column; justify-content: flex-end;
    background:
        linear-gradient(0deg, {BLACK} 0%, transparent 55%),
        linear-gradient(90deg, {BLACK} 20%, transparent 75%),
        radial-gradient(circle at 80% 30%, {RED} 0%, {DARK_RED} 32%, {CARD} 70%);
}}
.hero-kicker {{ color: {MUTED}; font-size: 13px; font-weight: 700; letter-spacing: 4px; }}
.hero-title {{ font-size: clamp(30px, 4.5vw, 58px); font-weight: 900; line-height: 1.05; margin: 8px 0 12px;
    max-width: 760px; }}
.hero-meta {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; color: {MUTED}; font-size: 14px; }}
.badge {{ border: 1px solid {MUTED}; padding: 0 8px; color: {WHITE}; font-size: 12px; }}
.hero-text {{ max-width: 620px; font-size: 15px; line-height: 1.55; margin-top: 12px; }}

.row-title {{ font-size: 20px; font-weight: 700; margin: 18px 0 2px; }}
.rail {{ display: flex; gap: 10px; overflow-x: auto; padding: 14px 4px 18px; scroll-snap-type: x proximity;
    scrollbar-color: {BORDER} transparent; }}
.tile {{
    flex: 0 0 180px; height: 260px; position: relative; overflow: hidden; scroll-snap-align: start;
    border-radius: 6px; border: 1px solid {BORDER};
    background: linear-gradient(160deg, {DEEP_RED} 0%, {DARK_RED} 35%, {CARD} 100%);
    transition: transform .25s ease, border-color .25s ease;
}}
.tile:hover, .tile:focus {{ transform: scale(1.07); border-color: {RED}; z-index: 2; outline: none; }}
.tile-front, .tile-back {{ position: absolute; inset: 0; padding: 14px; display: flex; flex-direction: column; }}
.tile-front {{ justify-content: flex-end; }}
.tile-back {{ background: {CARD}; opacity: 0; transition: opacity .25s ease; font-size: 12px; line-height: 1.45;
    color: {MUTED}; }}
.tile:hover .tile-back, .tile:focus .tile-back {{ opacity: 1; }}
.tile-name {{ font-size: 18px; font-weight: 800; line-height: 1.2; color: {WHITE};
    display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }}
.tile-sub {{ font-size: 12px; color: {MUTED}; margin-top: 6px; }}
.tile-desc {{ margin-top: 8px; display: -webkit-box; -webkit-line-clamp: 8; -webkit-box-orient: vertical;
    overflow: hidden; }}

[data-testid="stMetric"] {{ background-color: {CARD}; border: 1px solid {BORDER}; border-top: 3px solid {RED};
    padding: 18px; border-radius: 8px; }}
div[data-testid="stMetricValue"] {{ color: {WHITE}; }}

[data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {BORDER}; }}
[data-baseweb="tab"] p {{ font-size: 16px; font-weight: 700; }}

.stButton button, .stDownloadButton button {{ background: {RED}; color: {WHITE}; border: 0;
    border-radius: 4px; font-weight: 700; }}
.stButton button:hover, .stDownloadButton button:hover {{ background: {DEEP_RED}; color: {WHITE}; }}

@media (max-width: 700px) {{
    .hero {{ padding: 30px 20px; min-height: 260px; }}
    .tile {{ flex-basis: 140px; height: 210px; }}
}}
@media (prefers-reduced-motion: reduce) {{ .tile, .tile-back {{ transition: none; }} }}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD AND CLEAN DATA
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "show_id", "type", "title", "director", "cast", "country", "date_added",
    "release_year", "rating", "duration", "listed_in", "description",
]


@st.cache_data(show_spinner="Loading titles...")
def load_data(file_bytes):
    """Read and clean the CSV once per unique file."""
    data = pd.read_csv(io.BytesIO(file_bytes))
    data.columns = data.columns.str.strip().str.lower()

    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError("The dataset is missing these columns: " + ", ".join(sorted(missing)))

    # Trim text and turn blank strings into missing values.
    for column in REQUIRED_COLUMNS:
        if column != "release_year":
            data[column] = data[column].astype("string").str.strip().replace("", pd.NA)

    data = data.drop_duplicates()

    # Some copies of this dataset have a duration ("74 min") typed into the rating column.
    misplaced = data["duration"].isna() & data["rating"].str.fullmatch(r"\d+ min").fillna(False)
    data.loc[misplaced, "duration"] = data.loc[misplaced, "rating"]
    data.loc[misplaced, "rating"] = pd.NA

    data["release_year"] = pd.to_numeric(data["release_year"], errors="coerce")
    data["date_added"] = pd.to_datetime(data["date_added"], errors="coerce")
    data["duration_number"] = pd.to_numeric(
        data["duration"].str.extract(r"(\d+)", expand=False), errors="coerce"
    )
    data["primary_country"] = data["country"].str.split(",").str[0].str.strip()
    data["primary_genre"] = data["listed_in"].str.split(",").str[0].str.strip()

    data["type"] = data["type"].str.title().replace({"Tv Show": "TV Show"})
    return data[data["type"].isin(["Movie", "TV Show"])].reset_index(drop=True)


@st.cache_data
def to_csv_bytes(data):
    return data.to_csv(index=False).encode("utf-8")


# --------------------------------------------------
# 4. UI HELPERS
# --------------------------------------------------

def safe(value, fallback=""):
    """Escape CSV text before it goes into HTML."""
    if pd.isna(value):
        return fallback
    return html.escape(str(value)).replace("$", "&#36;")


def meta_line(row):
    year = "" if pd.isna(row["release_year"]) else str(int(row["release_year"]))
    return " • ".join(part for part in (year, safe(row["rating"]), safe(row["duration"])) if part)


def hero(row):
    st.markdown(
        '<div class="hero">'
        f'<div class="hero-kicker">FEATURED {safe(row["type"]).upper()}</div>'
        f'<div class="hero-title">{safe(row["title"], "Untitled")}</div>'
        '<div class="hero-meta">'
        f'<span class="badge">{safe(row["rating"], "NR")}</span>'
        f'<span>{"" if pd.isna(row["release_year"]) else int(row["release_year"])}</span>'
        f'<span>{safe(row["duration"])}</span>'
        f'<span>{safe(row["listed_in"])}</span>'
        '</div>'
        f'<div class="hero-text">{safe(row["description"], "No description available.")}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def rail(heading, data, limit=20):
    """A horizontally scrolling row of title cards; hover to read the description."""
    if data.empty:
        return
    tiles = "".join(
        '<div class="tile" tabindex="0">'
        '<div class="tile-front">'
        f'<div class="tile-name">{safe(row["title"], "Untitled")}</div>'
        f'<div class="tile-sub">{safe(row["primary_genre"])}</div>'
        '</div>'
        '<div class="tile-back">'
        f'<b style="color:{WHITE}">{safe(row["title"], "Untitled")}</b>'
        f'<span>{meta_line(row)}</span>'
        f'<span class="tile-desc">{safe(row["description"])}</span>'
        '</div>'
        '</div>'
        for row in data.head(limit).to_dict("records")
    )
    st.markdown(
        f'<div class="row-title">{heading}</div><div class="rail">{tiles}</div>',
        unsafe_allow_html=True,
    )


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def bar_chart(counts, title, color, ylabel):
    if counts.empty:
        st.info(f"No {ylabel.lower()} information is available.")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(counts.index.astype(str), counts.values, color=color)
    ax.set_title(title)
    ax.set_xlabel("Number of Titles")
    ax.grid(axis="y", visible=False)
    show(fig)


# --------------------------------------------------
# 5. SIDEBAR: DATASET
# --------------------------------------------------

st.sidebar.title("🎬 Netflix Analytics")
st.sidebar.caption("Explore movies and TV shows")

uploaded_file = st.sidebar.file_uploader("Upload Netflix CSV", type=["csv"])
default_path = Path(__file__).parent / "data" / "netflix_titles.csv"

try:
    if uploaded_file is not None:
        df = load_data(uploaded_file.getvalue())
    elif default_path.exists():
        df = load_data(default_path.read_bytes())
    else:
        st.error(
            "Netflix dataset not found. Place netflix_titles.csv "
            "inside the data folder or upload a CSV using the sidebar."
        )
        st.stop()
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

if df.empty:
    st.error("No valid Netflix records were found in this dataset.")
    st.stop()


# --------------------------------------------------
# 6. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

content_options = sorted(df["type"].unique().tolist())
selected_types = st.sidebar.multiselect("Content Type", content_options, default=content_options)

years = df["release_year"].dropna()
selected_years = None
if not years.empty and years.min() < years.max():  # a slider needs a real range
    low, high = int(years.min()), int(years.max())
    selected_years = st.sidebar.slider("Release Year", low, high, (low, high))

selected_countries = st.sidebar.multiselect("Country", sorted(df["primary_country"].dropna().unique()))
selected_genres = st.sidebar.multiselect("Primary Genre", sorted(df["primary_genre"].dropna().unique()))
search_text = st.sidebar.text_input("Search", placeholder="Title, actor or director...").strip()


# --------------------------------------------------
# 7. APPLY FILTERS
# --------------------------------------------------

mask = df["type"].isin(selected_types)
if selected_years is not None and selected_years != (low, high):
    mask &= df["release_year"].between(*selected_years)
if selected_countries:
    mask &= df["primary_country"].isin(selected_countries)
if selected_genres:
    mask &= df["primary_genre"].isin(selected_genres)
if search_text:
    matches = pd.Series(False, index=df.index)
    for column in ("title", "cast", "director"):
        matches |= df[column].str.contains(search_text, case=False, regex=False).fillna(False).astype(bool)
    mask &= matches

filtered_df = df[mask]


# --------------------------------------------------
# 8. HEADER AND TABS
# --------------------------------------------------

st.markdown('<p class="main-title">NETFLIX ANALYTICS DASHBOARD</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Explore content, genres, ratings, countries, and release trends.</p>',
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.info("No titles match these filters. Try widening them in the sidebar.")
    st.stop()

home_tab, analytics_tab, browse_tab = st.tabs(["Home", "Analytics", "Browse Data"])


# --------------------------------------------------
# 9. HOME: FEATURED TITLE AND ROWS
# --------------------------------------------------

recent = filtered_df.sort_values("date_added", ascending=False, na_position="last")

with home_tab:
    if st.button(" Surprise me"):
        st.session_state.featured_id = filtered_df["show_id"].sample(1).iloc[0]

    chosen = filtered_df[filtered_df["show_id"] == st.session_state.get("featured_id")]
    hero((chosen if not chosen.empty else recent).iloc[0])

    rail("Recently Added", recent)
    rail("Movies", recent[recent["type"] == "Movie"])
    rail("TV Shows", recent[recent["type"] == "TV Show"])
    rail("Classics", filtered_df.sort_values("release_year"))


# --------------------------------------------------
# 10. ANALYTICS
# --------------------------------------------------

with analytics_tab:
    st.subheader("📊 Content Overview")

    movie_count = int((filtered_df["type"] == "Movie").sum())
    tv_count = int((filtered_df["type"] == "TV Show").sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Titles", f"{len(filtered_df):,}")
    col2.metric("🎬 Movies", f"{movie_count:,}")
    col3.metric("📺 TV Shows", f"{tv_count:,}")
    col4.metric("🌍 Countries", f"{filtered_df['primary_country'].nunique():,}")
    st.caption("All summary cards and charts respond to the selected filters.")

    st.subheader("🎥 Movies vs. TV Shows")
    left, right = st.columns(2)

    with left:
        type_counts = pd.Series({"Movie": movie_count, "TV Show": tv_count})
        type_counts = type_counts[type_counts > 0]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.pie(
            type_counts.values,
            labels=type_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=[RED if name == "Movie" else DARK_RED for name in type_counts.index],
            wedgeprops={"edgecolor": WHITE, "linewidth": 1, "width": 0.45},
            pctdistance=0.77,
        )
        ax.set_title("Content Type Distribution")
        # keep the full axes area so both charts in this row render at the same height
        ax.set_frame_on(True)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_aspect("equal", adjustable="datalim")
        show(fig)

    with right:
        yearly = filtered_df["release_year"].dropna().astype(int).value_counts().sort_index()
        if yearly.empty:
            st.info("No release-year data is available.")
        else:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(yearly.index, yearly.values, color=RED, linewidth=2,
                    marker="o" if len(yearly) == 1 else None)
            ax.fill_between(yearly.index, yearly.values, color=RED, alpha=0.2)
            ax.set_title("Titles by Release Year")
            ax.set_xlabel("Release Year")
            ax.set_ylabel("Number of Titles")
            show(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("🎭 Popular Genres")
        bar_chart(filtered_df["primary_genre"].value_counts().head(10).sort_values(),
                  "Top 10 Primary Genres", RED, "Genre")
    with right:
        st.subheader("🌍 Top Countries")
        bar_chart(filtered_df["primary_country"].value_counts().head(10).sort_values(),
                  "Top 10 Countries by Title Count", DEEP_RED, "Country")

    st.subheader("⭐ Content Ratings")
    ratings = filtered_df["rating"].fillna("Unknown").value_counts().head(12).iloc[::-1]
    bar_chart(ratings, "Distribution of Content Ratings", RED, "Rating")

    st.subheader("📈 Duration Analysis")
    durations = filtered_df.loc[filtered_df["type"] == "Movie", "duration_number"].dropna()

    if durations.empty:
        st.info("No movie duration data is available for the current filters.")
    else:
        values = durations.to_numpy(dtype=float)
        left, right = st.columns(2)
        left.metric("Average Movie Duration", f"{np.mean(values):.1f} minutes")
        right.metric("Median Movie Duration", f"{np.median(values):.1f} minutes")

        fig, ax = plt.subplots(figsize=(12, 4))
        sns.histplot(x=values, bins=25, color=HIST_RED, ax=ax)
        ax.set_title("Distribution of Movie Durations")
        ax.set_xlabel("Duration in Minutes")
        ax.set_ylabel("Number of Movies")
        show(fig)


# --------------------------------------------------
# 11. DATA TABLE AND DOWNLOAD
# --------------------------------------------------

with browse_tab:
    st.subheader("📋 Netflix Titles Dataset")
    st.write(f"Showing {len(filtered_df):,} records matching your filters.")

    st.dataframe(
        filtered_df[[
            "show_id", "type", "title", "director", "country", "release_year",
            "rating", "duration", "listed_in", "description",
        ]],
        hide_index=True,
        column_config={"release_year": st.column_config.NumberColumn("release_year", format="%d")},
    )

    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=to_csv_bytes(filtered_df),
        file_name="netflix_filtered_data.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "Netflix Analytics Dashboard | Built with Python, NumPy, "
    "Pandas, Matplotlib, Seaborn, and Streamlit."
)
st.caption(
    "Educational data analysis project. Netflix is a trademark "
    "of its respective owner; this project is not affiliated with Netflix."
)
