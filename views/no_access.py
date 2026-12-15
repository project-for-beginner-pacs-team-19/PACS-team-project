"""역할이 없거나 알 수 없는 계정이 로그인했을 때 보이는 페이지."""

import streamlit as st

from service_modules.session import Session

me = Session.actor()
st.error("이 계정에는 사용할 수 있는 페이지 권한이 없습니다. 관리자에게 역할 지정을 요청하세요.")
if me is not None:
    st.caption(f"계정: {me.email} · 역할: {me.get_role or '(없음)'}")
st.button("로그아웃", on_click=Session.sign_out)
