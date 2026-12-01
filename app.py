import streamlit as st

from service_modules.authentication import get_role, session_watcher, sign_out, validate_session

# 세션 확인: 없거나 무효면 None
st.session_state.setdefault("session", None)
session = validate_session(st.session_state.session)
st.session_state.session = session

st.set_page_config(
    page_title="PACS",
    layout="centered" if session is None else "wide",
)

if session is None:
    pages = [st.Page("views/login.py", title="로그인")]
elif get_role(session) == "admin":
    pages = [st.Page("views/admin.py", title="관리자창", default=True)]
else:
    pages = [st.Page("views/viewer.py", title="Viewer", default=True)]

pg = st.navigation(pages, position="hidden")

if session is not None:
    session_watcher()  # 조작이 없어도 주기적으로 세션 확인

pg.run()
