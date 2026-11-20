"""HPR launch-day planner (Streamlit entry point).

Run from this folder with:
    .venv/bin/streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="HPR Launch Planner", page_icon=":material/rocket_launch:", layout="wide")

from ui import common, flightlog_page, library_page, plan_page, settings_page, sites_page  # noqa: E402

pages = [
    st.Page(plan_page.render, title="Plan launch", icon=":material/rocket_launch:", url_path="plan", default=True),
    st.Page(library_page.render, title="Rocket library", icon=":material/inventory_2:", url_path="library"),
    st.Page(flightlog_page.render, title="Flight log", icon=":material/flight_land:", url_path="flights"),
    st.Page(sites_page.render, title="Sites", icon=":material/map:", url_path="sites"),
    st.Page(settings_page.render, title="Settings", icon=":material/settings:", url_path="settings"),
]
navigation = st.navigation(pages)
common.disclaimer()
navigation.run()
