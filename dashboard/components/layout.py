
"""Application chrome shared by every page."""

from pathlib import Path

import streamlit as st

_CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "style.css"


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

NAV = (
    (
        "Portfolio",
        (
            ("app.py", "Overview", ":material/dashboard:"),
            ("pages/1_Portfolio_Optimisation.py", "Allocation", ":material/pie_chart:"),
            ("pages/4_Efficient_Frontier.py", "Efficient frontier", ":material/show_chart:"),
        ),
    ),
    (
        "Research",
        (
            ("pages/5_Forecasting.py", "Forecasting", ":material/model_training:"),
            ("pages/8_Supervised_Learning.py", "Supervised learning", ":material/psychology:"),
            ("pages/7_Unsupervised_Learning.py", "Unsupervised learning", ":material/hub:"),
            ("pages/6_Risk_Analytics.py", "Risk", ":material/monitoring:"),
            ("pages/3_Stock_Analysis.py", "Single names", ":material/candlestick_chart:"),
        ),
    ),
    (
        "Review",
        (
            (
                "pages/2_Model_Comparison.py",
                "Strategy comparison",
                ":material/compare_arrows:",
            ),
        ),
    ),
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

def mount_page(
    *,
    document_title: str,
    eyebrow: str,
    title: str,
    lede: str,
    page_icon=":material/query_stats:",
    heading_icon=None,
) -> None:
    """Configure the page, inject the design system, and draw the shell."""

    st.set_page_config(
        page_title=document_title,
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _inject_css()
    _sidebar()
    _header(eyebrow, title, lede, heading_icon)


# ==================================================
# SECTION HEADING
# ==================================================

def section(title: str, note: str | None = None) -> None:
    """Section heading with the desk type scale."""

    st.markdown(
        f'<div class="section-head"><h2>{title}</h2></div>',
        unsafe_allow_html=True,
    )

    if note:
        st.caption(note)


# ==================================================
# CSS
# ==================================================

def _inject_css() -> None:
    css = _CSS_PATH.read_text(encoding="utf-8")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )


# ==================================================
# SIDEBAR
# ==================================================

def _sidebar() -> None:

    with st.sidebar:

        st.markdown(
            """
            <div class="brand">
                <div class="brand-rule"></div>
                <div class="brand-name">Equity desk</div>
                <div class="brand-sub">Cross-market research</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for group, links in NAV:

            st.markdown(
                f'<div class="nav-label">{group}</div>',
                unsafe_allow_html=True,
            )

            for path, label, icon in links:

                st.page_link(
                    path,
                    label=label,
                    icon=icon,
                )

        st.markdown(
            """
            <div class="side-foot">
                Screens read published files.
                Notebooks, models, and result tables are left unchanged.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================================================
# PAGE HEADER
# ==================================================

def _header(
    eyebrow: str,
    title: str,
    lede: str,
    heading_icon=None,
) -> None:

    icon_html = ""

    if heading_icon:
        import base64

        icon_data = Path(heading_icon).read_bytes()
        icon_base64 = base64.b64encode(icon_data).decode("utf-8")

        icon_html = (
            f'<img src="data:image/svg+xml;base64,{icon_base64}" '
            'class="page-heading-icon" alt="">'
        )

    st.markdown(
        f"""
        <header class="desk-header">
            <div class="desk-kicker">{eyebrow}</div>
            <h1>
                {icon_html}
                {title}
            </h1>
            <p>{lede}</p>
        </header>
        """,
        unsafe_allow_html=True,
    )
