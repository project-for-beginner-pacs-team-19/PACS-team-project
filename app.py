import streamlit as st

if "user" not in st.session_state:
    st.session_state.user = None

is_logged_in = st.session_state.user is not None

st.set_page_config(
    page_title="PACS",
    layout="wide" if is_logged_in else "centered",
)

if not is_logged_in:
    pg = st.navigation([st.Page("views/login.py", title="로그인")], position="hidden")
else:
    pg = st.navigation([st.Page("views/viewer.py", title="Viewer", default=True)], position="hidden")

pg.run()