from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Wall Vibe Prints | Sales Studio",
    page_icon=":material/brush:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#19211f; --muted:#6b7671; --line:#dce5df; --mint:#dff3e8; --green:#18734e; --coral:#e46e55; --cream:#f7f8f3; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color:var(--ink); }
    .stApp { background:var(--cream); color:var(--ink); }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
    .stApp [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label { color:var(--ink) !important; }
    [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small { color:var(--muted) !important; }
    .block-container { max-width: 1480px; padding: 2.2rem 3.3rem 3rem; }
    h1, h2, h3 { font-family:'Space Grotesk', sans-serif; letter-spacing:0; }
    h1 { font-size:2.35rem !important; line-height:1.05 !important; }
    h2 { font-size:1.1rem !important; margin-top:1.5rem !important; }
    [data-testid="stSidebar"] { background:#eef3ed; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] .block-container { padding:2rem 1.35rem; }
    .eyebrow { color:var(--green); font-size:.73rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }
    .subtitle { color:var(--muted); font-size:1rem; margin-top:-.8rem; }
    .section-label { color:var(--muted); font-size:.76rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin:1.6rem 0 .65rem; }
    .kpi { background:white; border:1px solid var(--line); border-radius:8px; padding:1rem 1.05rem .9rem; min-height:116px; box-shadow:0 2px 8px rgba(25,33,31,.025); }
    .kpi-label { color:var(--muted); font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
    .kpi-value { font-family:'Space Grotesk'; font-size:1.72rem; font-weight:700; margin:.35rem 0 .25rem; }
    .kpi-delta { font-size:.75rem; font-weight:600; }
    .positive { color:var(--green); } .negative { color:var(--coral); }
    .insight { background:var(--mint); border-left:4px solid var(--green); border-radius:4px; padding:.9rem 1rem; color:#24553e; font-size:.84rem; line-height:1.45; }
    .stButton > button { border-radius:5px; }
    </style>
    """,
    unsafe_allow_html=True,
)

px.defaults.template = "plotly_white"


def read_uploaded_csv(uploaded_file, parse_dates=None):
    if uploaded_file is None:
        return None
    try:
        return pd.read_csv(uploaded_file, parse_dates=parse_dates)
    except Exception as exc:
        st.sidebar.error(f"Could not read {uploaded_file.name}: {exc}")
        return None


def prepare_uploaded_sales(fact: pd.DataFrame, products: pd.DataFrame | None) -> pd.DataFrame:
    fact = fact.copy()
    fact["order_date"] = pd.to_datetime(fact["order_date"])
    fact["units"] = pd.to_numeric(fact["units"], errors="coerce").fillna(0)
    fact["discount"] = pd.to_numeric(fact["discount"], errors="coerce").fillna(0)
    if "returned" in fact.columns:
        fact["returned"] = fact["returned"].astype(bool)

    if "unit_price" not in fact.columns and products is not None:
        product_cols = [
            "sku",
            "product",
            "category",
            "finish",
            "size",
            "unit_price",
            "unit_cost",
        ]
        available_product_cols = [col for col in product_cols if col in products.columns]
        if "sku" in fact.columns and "unit_price" in available_product_cols:
            fact = fact.merge(products[available_product_cols], on="sku", how="left")

    if "unit_price" not in fact.columns or "unit_cost" not in fact.columns:
        raise ValueError(
            "Sales CSV must contain unit_price/unit_cost, or the Products CSV must provide them via sku."
        )

    fact["revenue"] = fact["units"] * fact["unit_price"] * (1 - fact["discount"])
    fact["gross_profit"] = fact["revenue"] - fact["units"] * fact["unit_cost"]
    return fact


@st.cache_data
def build_model() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    categories = ["Posters", "Stickers"]
    regions = ["North", "South", "East", "West"]
    channels = ["E-commerce", "In-store"]
    start_date = pd.Timestamp("2026-03-01")
    end_date = pd.Timestamp("2026-09-30")
    products = pd.DataFrame(
        [
            ("PST-MATTE", "Poster", "Posters", "Matte", "Whole page", 39, 16),
            ("PST-GLOSSY", "Poster", "Posters", "Glossy", "Whole page", 29, 12),
            ("PST-PLAIN", "Poster", "Posters", "Plain", "Whole page", 19, 8),
            ("PST-FULL", "Poster", "Posters", "Premium", "Whole page", 60, 25),
            ("STK-SMALL", "Sticker", "Stickers", "Matte", "Small", 7, 2),
            ("STK-MEDIUM", "Sticker", "Stickers", "Matte", "Medium", 12, 4),
            ("STK-LARGE", "Sticker", "Stickers", "Matte", "Large", 20, 7),
        ], columns=["sku", "product", "category", "finish", "size", "unit_price", "unit_cost"]
    )
    n = 1600
    fact = pd.DataFrame({
        "order_date": pd.date_range(start_date, end_date).to_series().sample(n, replace=True, random_state=42).values,
        "region": rng.choice(regions, n, p=[.28, .22, .25, .25]),
        "channel": rng.choice(channels, n, p=[.43, .57]),
        "sku": rng.choice(products.sku, n),
        "customer_type": rng.choice(["New", "Returning"], n, p=[.38, .62]),
        "units": rng.integers(1, 5, n),
        "discount": rng.choice([0, .05, .1, .15], n, p=[.45, .3, .2, .05]),
        "returned": rng.choice([False, True], n, p=[.94, .06]),
    })
    fact["order_date"] = pd.to_datetime(fact["order_date"])
    fact = fact.merge(products, on="sku", how="left")
    fact["revenue"] = fact["units"] * fact["unit_price"] * (1 - fact["discount"])
    fact["gross_profit"] = fact["revenue"] - fact["units"] * fact["unit_cost"]
    fact["store"] = fact["region"] + " Studio " + rng.choice(["A", "B", "C"], n)
    fact["employees"] = rng.integers(8, 24, n)
    inventory = products[["sku", "product", "category"]].copy()
    inventory["on_hand"] = rng.integers(25, 480, len(products))
    inventory["reorder_point"] = rng.integers(40, 100, len(products))
    inventory["sell_through"] = rng.uniform(.42, .91, len(products))
    return fact, products, inventory


st.sidebar.markdown('<div class="eyebrow">WALL VIBE / PRINT STUDIO</div>', unsafe_allow_html=True)
st.sidebar.title("Sales view")
st.sidebar.caption("Use sample data or upload your own CSV files for this dashboard.")

st.sidebar.subheader("Data source")
use_sample_data = st.sidebar.radio("Choose data source", ["Sample data", "Upload CSV files"], index=0)

if "sales_upload" not in st.session_state:
    st.session_state.sales_upload = None
if "products_upload" not in st.session_state:
    st.session_state.products_upload = None
if "inventory_upload" not in st.session_state:
    st.session_state.inventory_upload = None

if use_sample_data == "Sample data":
    fact, products, inventory = build_model()
    st.sidebar.caption("Using built-in sample data.")
    if st.sidebar.button("Clear uploaded data"):
        st.session_state.sales_upload = None
        st.session_state.products_upload = None
        st.session_state.inventory_upload = None
        st.rerun()
else:
    sales_file = st.sidebar.file_uploader("Sales CSV", type=["csv"], key="sales_upload")
    products_file = st.sidebar.file_uploader("Products CSV", type=["csv"], key="products_upload")
    inventory_file = st.sidebar.file_uploader("Inventory CSV", type=["csv"], key="inventory_upload")

    if st.sidebar.button("Use sample data instead"):
        st.session_state.sales_upload = None
        st.session_state.products_upload = None
        st.session_state.inventory_upload = None
        st.rerun()

    if sales_file is not None and products_file is not None and inventory_file is not None:
        fact = read_uploaded_csv(sales_file, parse_dates=["order_date"])
        products = read_uploaded_csv(products_file)
        inventory = read_uploaded_csv(inventory_file)

        required_fact_cols = {"order_date", "region", "channel", "sku", "customer_type", "units", "discount", "returned"}
        required_product_cols = {"sku", "product", "category", "finish", "size", "unit_price", "unit_cost"}
        required_inventory_cols = {"sku", "product", "category", "on_hand", "reorder_point", "sell_through"}

        if fact is not None and products is not None and inventory is not None:
            missing_fact = sorted(required_fact_cols - set(fact.columns))
            missing_products = sorted(required_product_cols - set(products.columns))
            missing_inventory = sorted(required_inventory_cols - set(inventory.columns))

            if missing_fact or missing_products or missing_inventory:
                st.sidebar.warning(
                    "Uploaded files are missing columns. Using sample data instead.\n"
                    f"Sales missing: {missing_fact or 'none'}\n"
                    f"Products missing: {missing_products or 'none'}\n"
                    f"Inventory missing: {missing_inventory or 'none'}"
                )
                fact, products, inventory = build_model()
            else:
                try:
                    fact = prepare_uploaded_sales(fact, products)
                    st.sidebar.success("Using uploaded CSV data.")
                except ValueError as exc:
                    st.sidebar.warning(f"{exc} Using sample data instead.")
                    fact, products, inventory = build_model()
        else:
            fact, products, inventory = build_model()
    else:
        st.sidebar.warning("Upload all 3 CSV files to replace the sample data.")
        fact, products, inventory = build_model()

# ---------- Sidebar filters ----------
min_date, max_date = fact.order_date.min().date(), fact.order_date.max().date()
dates = st.sidebar.date_input("Reporting window", (min_date, max_date), min_value=min_date, max_value=max_date)
if isinstance(dates, tuple) and len(dates) == 2:
    start_date, end_date = dates
else:
    start_date, end_date = min_date, max_date
region_filter = st.sidebar.multiselect("Region", sorted(fact.region.unique()), default=sorted(fact.region.unique()))
channel_filter = st.sidebar.multiselect("Sales channel", sorted(fact.channel.unique()), default=sorted(fact.channel.unique()))
category_filter = st.sidebar.multiselect("Product type", sorted(fact.category.unique()), default=sorted(fact.category.unique()))
finish_filter = st.sidebar.multiselect("Finish", sorted(fact.finish.unique()), default=sorted(fact.finish.unique()))
size_filter = st.sidebar.multiselect("Size", sorted(fact['size'].unique()), default=sorted(fact['size'].unique()))

filtered = fact[
    fact.order_date.dt.date.between(start_date, end_date)
    & fact.region.isin(region_filter)
    & fact.channel.isin(channel_filter)
    & fact.category.isin(category_filter)
    & fact.finish.isin(finish_filter)
    & fact['size'].isin(size_filter)
].copy()

# ---------- Header ----------
st.markdown('<div class="eyebrow">WALL VIBE PRINTS · SALES STUDIO</div>', unsafe_allow_html=True)
st.title("Prints that make the wall feel alive")
st.markdown('<div class="subtitle">A focused read on poster and sticker orders, finishes, sizes, and stock pressure.</div>', unsafe_allow_html=True)

revenue = filtered.revenue.sum()
profit = filtered.gross_profit.sum()
margin = profit / revenue if revenue else 0
orders = len(filtered)
aov = revenue / orders if orders else 0
returns = filtered.returned.mean() if orders else 0
prev_start = start_date - (end_date - start_date)
prev = fact[fact.order_date.dt.date.between(prev_start, start_date - timedelta(days=1))]
prev_revenue = prev.revenue.sum()
growth = (revenue / prev_revenue - 1) if prev_revenue else 0

st.markdown('<div class="section-label">Executive summary</div>', unsafe_allow_html=True)
kpi_cols = st.columns(5)
def kpi_card(container, label, value, delta, positive=True):
    tone = "positive" if positive else "negative"
    container.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-delta {tone}">{delta}</div></div>', unsafe_allow_html=True)

kpi_card(kpi_cols[0], "Net revenue", f"₹{revenue:,.0f}", f"{'+' if growth >= 0 else ''}{growth:.1%} vs prior window", growth >= 0)
kpi_card(kpi_cols[1], "Gross margin", f"{margin:.1%}", f"${profit:,.0f} gross profit", margin >= .4)
kpi_card(kpi_cols[2], "Average order value", f"₹{aov:,.0f}", f"{orders:,} orders in window", True)
kpi_card(kpi_cols[3], "Return rate", f"{returns:.1%}", "Target below 6.0%", returns <= .06)
kpi_card(kpi_cols[4], "Inventory health", f"{(inventory.on_hand > inventory.reorder_point).mean():.0%}", f"{(inventory.on_hand <= inventory.reorder_point).sum()} SKUs need attention", (inventory.on_hand > inventory.reorder_point).mean() >= .75)

# ---------- Commercial performance ----------
st.markdown('<div class="section-label">Commercial performance</div>', unsafe_allow_html=True)
left, right = st.columns([1.55, 1])
with left:
    daily = filtered.assign(day=filtered.order_date.dt.to_period("M").dt.to_timestamp()).groupby("day", as_index=False).revenue.sum()
    fig = px.area(daily, x="day", y="revenue", color_discrete_sequence=["#18734e"])
    fig.update_layout(title="Monthly revenue trajectory", xaxis_title=None, yaxis_title=None, height=300, margin=dict(l=0,r=0,t=42,b=0), plot_bgcolor="white", paper_bgcolor="white")
    fig.update_traces(line_width=2.5, fillcolor="rgba(24,115,78,.14)", hovertemplate="₹%{y:,.0f}<extra></extra>")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
with right:
    channel = filtered.groupby("channel", as_index=False).revenue.sum()
    fig = px.pie(channel, names="channel", values="revenue", hole=.66, color="channel", color_discrete_map={"E-commerce":"#e46e55", "In-store":"#18734e"})
    fig.update_layout(title="Channel mix", height=300, margin=dict(l=0,r=0,t=42,b=0), showlegend=True, legend=dict(orientation="h", y=-.05), paper_bgcolor="white")
    fig.update_traces(textinfo="percent", hovertemplate="%{label}: ₹%{value:,.0f}<extra></extra>")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

col_a, col_b = st.columns(2)
with col_a:
    by_region = filtered.groupby("region", as_index=False).agg(revenue=("revenue", "sum"), margin=("gross_profit", "sum"))
    by_region["margin"] = by_region.margin / by_region.revenue
    fig = px.bar(by_region.sort_values("revenue"), x="revenue", y="region", orientation="h", color="margin", color_continuous_scale=["#f4c7aa", "#18734e"])
    fig.update_layout(title="Regional revenue and margin", height=300, xaxis_title=None, yaxis_title=None, coloraxis_colorbar_title="Margin", margin=dict(l=0,r=0,t=42,b=0), plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
with col_b:
    by_category = filtered.groupby("category", as_index=False).revenue.sum().sort_values("revenue", ascending=False)
    fig = px.bar(by_category, x="category", y="revenue", color="category", color_discrete_sequence=["#18734e", "#e46e55", "#e8a458", "#80a89a", "#9ab7a7"])
    fig.update_layout(title="Poster vs sticker contribution", height=300, xaxis_title=None, yaxis_title=None, showlegend=False, margin=dict(l=0,r=0,t=42,b=0), plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

st.markdown('<div class="section-label">Customer and operations pulse</div>', unsafe_allow_html=True)
customer_col, inventory_col, sku_col = st.columns([1, 1, 1.15])
with customer_col:
    customer_mix = filtered.customer_type.value_counts().rename_axis("customer_type").reset_index(name="orders")
    fig = px.bar(customer_mix, x="customer_type", y="orders", color="customer_type", color_discrete_map={"New":"#e46e55", "Returning":"#18734e"})
    fig.update_layout(title="New vs returning buyers", height=280, xaxis_title=None, yaxis_title=None, showlegend=False, margin=dict(l=0,r=0,t=42,b=0), plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
with inventory_col:
    inv_view = inventory.assign(status=np.where(inventory.on_hand <= inventory.reorder_point, "Reorder", "Healthy"))
    fig = px.bar(inv_view, x="product", y="on_hand", color="status", color_discrete_map={"Healthy":"#18734e", "Reorder":"#e46e55"})
    fig.update_layout(title="Stock on hand by print variant", height=280, xaxis_title=None, yaxis_title=None, showlegend=True, margin=dict(l=0,r=0,t=42,b=0), plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(tickangle=-35)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
with sku_col:
    top_skus = filtered.groupby(["sku", "product"], as_index=False).agg(revenue=("revenue", "sum"), units=("units", "sum")).sort_values("revenue", ascending=False).head(6)
    st.markdown('<div class="insight"><b>Studio read</b><br>Use the finish and size filters to spot the strongest print combinations. Keep the ₹60 whole-page poster visible as a premium anchor while monitoring sticker volume.</div>', unsafe_allow_html=True)
    st.dataframe(top_skus, hide_index=True, use_container_width=True, column_config={"revenue": st.column_config.NumberColumn("Revenue", format="₹%d"), "units": "Units"}, height=225)

st.caption(f"Showing {len(filtered):,} orders from {start_date:%d %b %Y} to {end_date:%d %b %Y}. Wall Vibe catalog: posters ₹19/₹29/₹39/₹60 and stickers ₹7/₹12/₹20.")
