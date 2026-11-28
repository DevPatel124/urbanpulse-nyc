"""UrbanPulse NYC: Streamlit entrypoint (navigation, sidebar, error handling).

Run from the repository root:
    python -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st  # noqa: E402

from app import config, data  # noqa: E402

VIEWS = Path(__file__).resolve().parent / "views"

# (file in app/views, title, Material icon), in navigation order.
PAGES = (
    ("overview.py", "Overview KPIs", ":material/dashboard:"),
    ("demand_map.py", "Demand Map", ":material/map:"),
    ("time_trends.py", "Time Trends", ":material/show_chart:"),
    ("forecast_explorer.py", "Forecast Explorer", ":material/insights:"),
    ("anomaly_monitor.py", "Anomaly Monitor", ":material/warning:"),
)


def render_sidebar() -> None:
    """Compact app/data summary under the navigation."""
    with st.sidebar:
        st.markdown(f"**{config.APP_TITLE}**")
        try:
            s = data.app_summary()
        except data.DataFileError as exc:
            st.warning(f"Data summary unavailable: `{exc.relpath}` "
                       f"{exc.problem}.")
            return
        st.caption(
            f"Study window: {s['study_start']:%d %b %Y} to "
            f"{s['study_end']:%d %b %Y}  \n"
            f"Validated trips: {s['total_trips']:,} "
            "(Yellow, Green, HVFHV)  \n"
            f"Aggregates built {s['built_at']}. "
            "Source: NYC TLC Trip Record Data."
        )


def main() -> None:
    st.set_page_config(
        page_title=config.APP_TITLE,
        page_icon=":material/local_taxi:",
        layout="wide",
    )
    pages = [
        st.Page(VIEWS / file, title=title, icon=icon, default=(i == 0))
        for i, (file, title, icon) in enumerate(PAGES)
    ]
    nav = st.navigation(pages)
    render_sidebar()
    try:
        nav.run()
    except data.DataFileError as exc:
        st.error(exc.markdown(), icon=":material/error:")


main()
