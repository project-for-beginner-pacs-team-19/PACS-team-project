
import streamlit as st

if "user" not in st.session_state:
    st.session_state.user = None

user = st.session_state.user

st.set_page_config(
    page_title="PACS",
    layout="centered" if user is None else "wide"
)

if user is None:
    pg = st.navigation([st.Page("views/login.py", title="로그인")], position="hidden")
else:
    if user.get("role") == "admin":
        pg = st.navigation([st.Page("views/admin.py", title="관리자창", default=True)], position="hidden")
    else:
        pg = st.navigation([st.Page("views/viewer.py", title="Viewer", default=True)], position="hidden")
pg.run()