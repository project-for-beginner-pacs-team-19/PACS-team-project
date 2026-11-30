import streamlit as st

st.set_page_config(page_title="PACS", layout="wide") #layout은 안전장치

if "user" not in st.session_state:
    st.session_state.user = None
if st.session_state.user is None:
    pg = st.navigation([st.Page("views/login.py", title="로그인")], position="hidden")
else:
    pg = st.navigation([st.Page("views/viewer.py", title="Viewer", default=True)], position="hidden")

pg.run()