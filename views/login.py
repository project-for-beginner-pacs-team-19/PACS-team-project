import streamlit as st
import pathlib
css_path = pathlib.Path("css/login_css.css")
st.html(f"<style>{css_path.read_text(encoding="utf-8")}</style>")

def authenticate(email, pw):
    # TODO: Firebase 연동 전까지 임시로 모두 통과
    return {"uid": "dev", "email": email or "dev@local", "id_token": None}

with st.container(key="login-box"):
    st.title("PACS 로그인", anchor=False)
    with st.form("login"):
        email = st.text_input("이메일")
        pw = st.text_input("비밀번호", type="password")
        ok = st.form_submit_button("로그인", use_container_width=True)

if ok:
    user = authenticate(email, pw)
    if user:
        st.session_state.user = user
        st.rerun()
    else:
        st.error("이메일 또는 비밀번호가 틀렸습니다.")
