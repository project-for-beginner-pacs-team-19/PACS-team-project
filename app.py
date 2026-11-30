import firebase_admin
import streamlit as st
@st.cache_resource
def get_db():
    if not firebase_admin._apps:  # 이미 초기화됐으면 다시 하지 않음
        cred = firebase_admin.credentials.Certificate(dict(st.secrets["firebase_service_account"]))
        firebase_admin.initialize_app(cred)
    return firebase_admin.firestore.client()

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