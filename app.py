import streamlit as st

from service_modules.session import Session

# 세션 확인: 로그인하지 않았거나 세션이 무효면 로그인 화면
st.session_state.setdefault("session", None)
logged_in = Session.allowed()
role = Session.actor().get_role if logged_in else None

st.set_page_config(
    page_title="PACS",
    layout="wide" if logged_in else "centered",
)

if not logged_in:
    pages = [st.Page("views/login.py", title="로그인")]
elif role == "admin":
    pages = [st.Page("views/admin.py", title="관리자창", default=True)]
elif role == "radiographer":
    pages = [st.Page("views/radiographer.py", title="방사선사", default=True)]
elif role == "doctor":
    pages = [st.Page("views/viewer.py", title="Viewer", default=True)]
else:  # 역할이 없거나 알 수 없는 계정
    pages = [st.Page("views/no_access.py", title="권한 없음", default=True)]

pg = st.navigation(pages, position="hidden")

if logged_in:
    Session.session_watcher()  # 조작이 없어도 주기적으로 세션 확인

pg.run()
