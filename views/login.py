import requests
import streamlit as st
import pathlib
from service_modules.db import get_user_role

css_path = pathlib.Path("css/login_css.css")
st.html(f"<style>{css_path.read_text(encoding="utf-8")}</style>")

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
            res = requests.post(
                url="https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword",
                params={"key": st.secrets["firebase"]["api_key"]},
                json={"email": email, "password": pw, "returnSecureToken": True},
                timeout=10
            )
            if res.status_code == 200:
                data = res.json()
                user = {
                    "uid": data["localId"],
                    "email": data["email"],
                    "id_token": data["idToken"],
                    "refresh_token": data["refreshToken"],
                    "role": get_user_role(data["localId"])
                }
                st.session_state.user = user
                st.rerun()
            elif res.status_code == 400:
                st.error("이메일 또는 비밀번호가 틀렸습니다.")
            else:
                st.error("일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요")
        except requests.RequestException:
            st.error("네트워크에 문제가 있습니다.")
