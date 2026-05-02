"""Factor Decay Lab — Streamlit Dashboard.

Launch:
    streamlit run app/dashboard.py
    streamlit run app/dashboard.py -- --config config/quick.yaml
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config

# --- Page Configuration ---
st.set_page_config(
    page_title="Factor Decay Lab",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2E4057;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1.2rem;
        border-left: 4px solid #048A81;
    }
    .stMetric {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
    }
    div[data-testid="stSidebar"] {
        background: #fafafa;
    }
</style>
""", unsafe_allow_html=True)


def load_table(name: str) -> pd.DataFrame:
    """Load a table from the outputs directory."""
    path = Path("outputs/tables") / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_chart_path(name: str) -> Path | None:
    """Get path to a chart image."""
    path = Path("outputs/charts") / f"{name}.png"
    return path if path.exists() else None


# --- Sidebar ---
with st.sidebar:
    st.title("Factor Decay Lab")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Factor Decay",
            "Stability & Churn",
            "Regime Analysis",
            "Backtest Performance",
            "Reports",
        ],
    )

    st.markdown("---")
    st.markdown("**Configuration**")

    config_options = {
        "Quick (20 stocks, 6yr)": "config/quick.yaml",
        "Default (SP500, 15yr)": "config/default.yaml",
        "Extended (SP500, 20yr)": "config/extended.yaml",
    }
    selected_config = st.selectbox("Config", list(config_options.keys()))
    config_path = config_options[selected_config]

    if Path(config_path).exists():
        config = load_config(config_path)
    else:
        config = {}
        st.warning("Config not found")

    st.markdown("---")
    st.caption("Factor Decay Lab v0.1.0")


# --- Pages ---

if page == "Overview":
    st.markdown('<p class="main-header">Factor Decay Lab</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">'
        'Measuring signal half-life and factor decay in equity strategies'
        '</p>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    ### Research Question

    > *"How long does a trading signal remain useful before it decays?"*

    Most backtests summarize performance over one long historical period.
    This project studies how factor effectiveness **changes through time** —
    measuring decay rates, estimating half-lives, and detecting signal death.
    """)

    st.warning(
        "**Survivorship Bias Notice:** This analysis uses current index constituents "
        "applied retroactively. Delisted/removed stocks are excluded. Absolute "
        "performance numbers are inflated; focus on relative decay rates across factors."
    )

    # Key metrics row
    hl_table = load_table("factor_half_life_summary")
    ic_table = load_table("rolling_ic_summary")
    bt_table = load_table("backtest_summary")
    warnings_table = load_table("decay_warnings")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        n_factors = len(ic_table) if not ic_table.empty else 0
        st.metric("Factors Analyzed", n_factors)
    with col2:
        if not hl_table.empty:
            median_hl = hl_table["half_life_days"].median()
            st.metric("Median Half-Life", f"{median_hl:.0f} days")
        else:
            st.metric("Median Half-Life", "—")
    with col3:
        if not ic_table.empty and "mean_ic" in ic_table.columns:
            avg_ic = ic_table["mean_ic"].mean()
            st.metric("Avg IC", f"{avg_ic:.4f}")
        else:
            st.metric("Avg IC", "—")
    with col4:
        n_warnings = len(warnings_table) if not warnings_table.empty else 0
        st.metric("Decay Warnings", n_warnings)

    st.markdown("---")

    # Half-life leaderboard
    st.subheader("Factor Half-Life Leaderboard")
    if not hl_table.empty:
        fig = px.bar(
            hl_table.sort_values("half_life_days", ascending=True),
            x="half_life_days",
            y="factor",
            orientation="h",
            color="confidence",
            color_discrete_map={"high": "#048A81", "medium": "#F97316", "low": "#DC2626"},
            title="Estimated Signal Half-Life (Trading Days)",
        )
        fig.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run the pipeline first to generate half-life estimates.")

    # Warnings
    if not warnings_table.empty:
        st.subheader("Latest Decay Warnings")
        st.dataframe(
            warnings_table[["factor", "severity", "category", "message"]],
            use_container_width=True,
            hide_index=True,
        )

    # Hero chart
    hero_path = load_chart_path("decay_dashboard_hero")
    if hero_path:
        st.markdown("---")
        st.subheader("Decay Dashboard")
        st.image(str(hero_path), use_container_width=True)


elif page == "Factor Decay":
    st.header("Factor Decay Analysis")

    tab1, tab2, tab3 = st.tabs(["IC Decay Curves", "Half-Life Estimates", "Rolling IC"])

    with tab1:
        chart_path = load_chart_path("ic_decay_curve")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)
        else:
            st.info("IC decay curve not yet generated. Run the pipeline.")

    with tab2:
        hl_table = load_table("factor_half_life_summary")
        if not hl_table.empty:
            st.dataframe(hl_table, use_container_width=True, hide_index=True)

            fig = px.bar(
                hl_table.sort_values("half_life_days"),
                x="half_life_days", y="factor",
                color="method", orientation="h",
                title="Half-Life by Factor and Method",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No half-life data available.")

    with tab3:
        chart_path = load_chart_path("rolling_ic_by_factor")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)

        ic_table = load_table("rolling_ic_summary")
        if not ic_table.empty:
            st.subheader("IC Summary Statistics")
            st.dataframe(ic_table, use_container_width=True, hide_index=True)


elif page == "Stability & Churn":
    st.header("Factor Stability & Signal Churn")

    tab1, tab2, tab3 = st.tabs(["Top-Decile Overlap", "Signal Churn", "Stability Metrics"])

    with tab1:
        chart_path = load_chart_path("top_decile_overlap")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)
        else:
            st.info("Chart not yet generated.")

    with tab2:
        chart_path = load_chart_path("signal_churn")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)

    with tab3:
        stab_table = load_table("factor_stability_summary")
        if not stab_table.empty:
            st.dataframe(stab_table, use_container_width=True, hide_index=True)

    # Correlation drift
    st.markdown("---")
    st.subheader("Factor Correlation Drift")
    chart_path = load_chart_path("factor_correlation_drift")
    if chart_path:
        st.image(str(chart_path), use_container_width=True)


elif page == "Regime Analysis":
    st.header("Regime-Conditional Factor Performance")

    chart_path = load_chart_path("regime_factor_performance")
    if chart_path:
        st.image(str(chart_path), use_container_width=True)

    regime_table = load_table("regime_performance")
    if not regime_table.empty:
        st.subheader("Performance by Regime")
        st.dataframe(regime_table, use_container_width=True, hide_index=True)

        # Interactive pivot
        if "regime" in regime_table.columns and "factor" in regime_table.columns:
            st.subheader("IC Heatmap by Regime")
            if "mean_ic" in regime_table.columns:
                pivot = regime_table.pivot_table(
                    values="mean_ic", index="factor", columns="regime"
                )
                fig = px.imshow(
                    pivot, color_continuous_scale="RdYlGn",
                    title="Mean IC by Factor and Regime",
                    aspect="auto",
                )
                st.plotly_chart(fig, use_container_width=True)


elif page == "Backtest Performance":
    st.header("Backtest Results")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Summary", "Equity Curves", "Drawdowns", "Transaction Costs"
    ])

    with tab1:
        bt_table = load_table("backtest_summary")
        if not bt_table.empty:
            st.dataframe(bt_table, use_container_width=True, hide_index=True)

            # Sharpe comparison
            if "sharpe_ratio" in bt_table.columns:
                fig = px.bar(
                    bt_table.sort_values("sharpe_ratio", ascending=True),
                    x="sharpe_ratio", y="factor", orientation="h",
                    title="Sharpe Ratio by Factor Strategy",
                    color="sharpe_ratio",
                    color_continuous_scale="RdYlGn",
                )
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        chart_path = load_chart_path("equity_curves")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)

        chart_path = load_chart_path("rolling_sharpe_by_factor")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)

    with tab3:
        chart_path = load_chart_path("drawdowns")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)

    with tab4:
        cost_table = load_table("transaction_cost_impact")
        if not cost_table.empty:
            st.dataframe(cost_table, use_container_width=True, hide_index=True)

        chart_path = load_chart_path("turnover_vs_return")
        if chart_path:
            st.image(str(chart_path), use_container_width=True)


elif page == "Reports":
    st.header("Generated Reports")

    reports_dir = Path("outputs/reports")

    if reports_dir.exists():
        report_files = sorted(reports_dir.glob("*.md"))

        if report_files:
            selected_report = st.selectbox(
                "Select Report",
                report_files,
                format_func=lambda x: x.stem.replace("_", " ").title(),
            )

            if selected_report.exists():
                content = selected_report.read_text()
                st.markdown(content)
        else:
            st.info("No reports generated yet. Run the pipeline first.")
    else:
        st.info("Reports directory not found. Run the pipeline first.")

    st.markdown("---")
    st.subheader("Download Tables")

    tables_dir = Path("outputs/tables")
    if tables_dir.exists():
        csv_files = sorted(tables_dir.glob("*.csv"))
        for csv_file in csv_files:
            with open(csv_file, "r") as f:
                st.download_button(
                    label=f"Download {csv_file.stem}.csv",
                    data=f.read(),
                    file_name=csv_file.name,
                    mime="text/csv",
                )

    st.markdown("---")
    st.subheader("Chart Gallery")

    charts_dir = Path("outputs/charts")
    if charts_dir.exists():
        chart_files = sorted(charts_dir.glob("*.png"))
        if chart_files:
            cols = st.columns(2)
            for i, chart_file in enumerate(chart_files):
                with cols[i % 2]:
                    st.image(str(chart_file), caption=chart_file.stem.replace("_", " ").title())
