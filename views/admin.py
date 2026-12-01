import streamlit as st

from service_modules.authentication import require_admin

session = require_admin()

st.title("관리자", anchor=False)

# 계정 생성, 역할 변경 같은 중요한 작업은 실행 직전에 다시 확인한다:
#     require_admin(force=True)
