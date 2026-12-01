import pathlib
import streamlit as st
from service_modules.authentication import AuthError, sign_in

css_path = pathlib.Path(__file__).resolve().parent.parent / "css" / "login_css.css"
css = css_path.read_text(encoding="utf-8")
st.html(f"<style>{css}</style>")

with st.container(key="login-box"):
    st.title("PACS 로그인", anchor=False)
    with st.form("login"):
        email = st.text_input("이메일")
        pw = st.text_input("비밀번호", type="password")
        submit = st.form_submit_button("로그인", use_container_width=True)

if submit:
    if not email or not pw:
        st.error("이메일 또는 비밀번호가 비어있습니다.")
    else:
        try:
            session = sign_in(email, pw)
        except AuthError as e:
            st.error(e.message)
        else:
            st.session_state.session = session
            st.rerun()
