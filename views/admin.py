import pathlib
import streamlit as st
from service_modules.audit import get_admin_logs, get_login_logs
from service_modules.session import Session
from service_modules.dicom_store import get_recent_studies
from service_modules.reading import (
    COMPLETED,
    READING,
    STATUS_NAMES,
    WAITING,
    do_force_release,
    get_reading_studies,
    get_status_history,
)
from service_modules.user_admin import (
    MIN_PASSWORD_LENGTH,
    ROLES,
    do_create_user,
    do_delete_user,
    do_set_disabled,
    get_manageable_users,
    get_users,
)

css_path = pathlib.Path(__file__).resolve().parent.parent / "css" / "admin.css"
css = css_path.read_text(encoding="utf-8")
st.html(f"<style>{css}</style>")

Session.require_admin()
me = Session.actor()

# ================================================================ 화면
# 왼쪽: 작업 종류 선택 / 가운데: 기능 버튼과 입력 / 오른쪽: 조회 결과

# 검색 select box에서 사용하는 조회 log개수 상수
LOG_LIMITS = [50, 100, 300, 1000]

def _select_action(task, action):
    st.session_state.admin_action[task] = action
    st.session_state.admin_result = None

def _finish(result):
    """작업 결과를 저장하고 다시 그린다. 성공하면 입력 위젯을 비운다."""
    st.session_state.admin_result = result
    if result["ok"]:
        st.session_state.admin_nonce += 1
    st.rerun()

def _nonce_key(name):
    return f"{name}_{st.session_state.admin_nonce}"


def _show_result():
    result = st.session_state.admin_result
    if not result:
        return
    if result["ok"]:
        st.success(result["message"])
    elif result.get("rows"):
        st.warning(result["message"])  # 일부만 실패
    else:
        st.error(result["message"])


def _table(rows):
    if rows is None:
        st.error("데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        return
    st.caption(f"{len(rows)}건")
    st.dataframe(rows, hide_index=True, width="stretch")


def _selected_uid(table_key, rows):
    """조회 표에서 선택한 행의 UID. 선택이 없으면 None."""
    state = st.session_state.get(table_key)
    if not state or not rows:
        return None
    selected = state["selection"]["rows"]
    if not selected or selected[0] >= len(rows):
        return None
    return rows[selected[0]]["UID"]


def _user_actions(uid):
    """조회 표에서 고른 사용자에 대한 작업 (활성/비활성, 삭제)."""
    if uid is None:
        st.caption("오른쪽 목록에서 사용자를 선택하면 활성/비활성, 삭제를 할 수 있습니다.")
        return
    if uid == me.uid:
        st.info("자기 자신의 계정은 변경할 수 없습니다.")
        return
    users = get_manageable_users(me)
    target = users.get(uid) if users else None
    if target is None:
        st.error("선택한 사용자 정보를 불러오지 못했습니다.")
        return

    disabled = target["disabled"]
    st.write(f'**{target["email"]}** ({target["name"] or "-"}) · 현재 **{"비활성" if disabled else "활성"}**')
    if st.button("활성화" if disabled else "비활성화", width="stretch"):
        _finish(do_set_disabled(uid, not disabled))

    st.warning("계정 삭제는 되돌릴 수 없습니다.")
    confirm = st.text_input("삭제하려면 이 계정의 이메일을 입력하세요", key=_nonce_key(f"delete_confirm_{uid}"))
    if st.button("계정 삭제", type="primary", width="stretch",
                 disabled=confirm.strip() != target["email"]):
        _finish(do_delete_user(uid, confirm, target["email"]))


# ---------------------------------------------------------------- 작업별 화면

def view_user_list(middle, right):
    with middle:
        query = st.text_input("검색 (이메일, 이름)", key="user_query")
        roles = st.multiselect("역할", list(ROLES), format_func=ROLES.get, key="user_roles")
        status = st.radio("상태", ["전체", "활성", "비활성"], horizontal=True, key="user_status")

    rows = get_users(query, roles, status)
    # 검색 조건이 바뀌거나 작업이 끝나면 표의 선택이 초기화되도록 키에 반영한다.
    table_key = f"user_table_{query}_{'-'.join(roles)}_{status}_{st.session_state.admin_nonce}"

    with middle:
        st.divider()
        _user_actions(_selected_uid(table_key, rows))
    with right:
        _show_result()
        if rows is None:
            _table(rows)
        else:
            st.caption(f"{len(rows)}건")
            st.dataframe(rows, hide_index=True, width="stretch", key=table_key,
                         on_select="rerun", selection_mode="single-row")


def view_create_user(middle, right):
    with middle:
        with st.form("create_user", clear_on_submit=True):
            email = st.text_input("이메일")
            name = st.text_input("이름")
            role = st.selectbox("역할", list(ROLES), format_func=ROLES.get, index=list(ROLES).index("radiographer"))
            password = st.text_input("임시 비밀번호", type="password", help=f"{MIN_PASSWORD_LENGTH}자 이상")
            password_check = st.text_input("비밀번호 확인", type="password")
            if st.form_submit_button("계정 생성", type="primary", width="stretch"):
                _finish(do_create_user(email, name, role, password, password_check))
    with right:
        _show_result()
        _table(get_users())


def view_admin_logs(middle, right):
    with middle:
        limit = st.selectbox("최근 몇 건", LOG_LIMITS, index=1, key="admin_log_limit")
        query = st.text_input("검색", key="admin_log_query")
    with right:
        _table(get_admin_logs(limit, query))


def view_login_logs(middle, right):
    with middle:
        limit = st.selectbox("최근 몇 건", LOG_LIMITS, index=1, key="login_log_limit")
        query = st.text_input("검색", key="login_log_query")
    with right:
        _table(get_login_logs(limit, query))


def view_recent_studies(middle, right):
    with middle:
        limit = st.selectbox("최근 몇 건", LOG_LIMITS, index=0, key="study_limit")
        query = st.text_input("검색 (환자, 설명)", key="study_query")
    with right:
        _table(get_recent_studies(limit, query))


def _reading_actions(study_uid, rows):
    """판독 현황 표에서 고른 검사의 상태 이력, 판독 중이면 잠금 해제."""
    if study_uid is None:
        st.caption("오른쪽 목록에서 검사를 선택하면 판독 이력을 보고, 판독 중인 검사는 잠금을 해제할 수 있습니다.")
        return
    row = next(r for r in rows if r["UID"] == study_uid)
    st.write(f'**{row["환자 ID"]} {row["환자명"]}** · {row["검사일"]} {row["설명"]} · 현재 **{row["판독 상태"]}**')
    if row["판독 상태"] == STATUS_NAMES[READING]:
        st.warning(f'{row["판독의"]}님이 판독 중입니다. 잠금을 해제하면 판독 대기로 돌아가고 '
                   "임시 저장된 판독문은 남습니다.")
        reason = st.text_input("잠금 해제 사유", key=_nonce_key(f"release_reason_{study_uid}"))
        if st.button("잠금 해제", type="primary", width="stretch", disabled=not reason.strip()):
            _finish(do_force_release(study_uid, reason))
    st.caption("판독 상태 이력")
    _table(get_status_history(study_uid))


def view_reading_status(middle, right):
    with middle:
        limit = st.selectbox("최근 몇 건", LOG_LIMITS, index=0, key="reading_limit")
        statuses = st.multiselect("판독 상태", [WAITING, READING, COMPLETED], format_func=STATUS_NAMES.get,
                                  key="reading_statuses")
        query = st.text_input("검색 (환자, 판독의, 설명)", key="reading_query")

    rows = get_reading_studies(limit, statuses, query)
    table_key = f"reading_table_{limit}_{'-'.join(statuses)}_{query}_{st.session_state.admin_nonce}"

    with middle:
        st.divider()
        _reading_actions(_selected_uid(table_key, rows), rows)
    with right:
        _show_result()
        if rows is None:
            _table(rows)
        else:
            counts = {name: sum(r["판독 상태"] == name for r in rows) for name in STATUS_NAMES.values()}
            st.caption(f"{len(rows)}건 · " + ", ".join(f"{k} {v}" for k, v in counts.items()))
            st.dataframe(rows, hide_index=True, width="stretch", key=table_key,
                         on_select="rerun", selection_mode="single-row")

#화면구성은 TASK key와 TASK value에 따라 달라지며
#TASK value에 따라 호출되는 view 함수는 VIEWS가 저장한다

TASKS = {
    "사용자 관리": ["사용자 조회", "계정 생성"],
    "로그": ["관리자 작업 로그", "로그인 기록"],
    "DICOM": ["업로드 내역"],
    "판독": ["판독 현황"],
}

VIEWS = {
    "사용자 조회": view_user_list,
    "계정 생성": view_create_user,
    "관리자 작업 로그": view_admin_logs,
    "로그인 기록": view_login_logs,
    "업로드 내역": view_recent_studies,
    "판독 현황": view_reading_status,
}

# 주요 레이아웃 변수의 초기화
st.session_state.setdefault("admin_action", {task: actions[0] for task, actions in TASKS.items()})
st.session_state.setdefault("admin_result", None)
st.session_state.setdefault("admin_nonce", 0)  # 작업 성공 후 입력 위젯을 비우기 위한 키 접미사
st.session_state.setdefault("admin_prev_task", list(TASKS.keys())[0])  # 작업 종류가 바뀌었는지 알기 위한 직전 선택
action = st.session_state.admin_action[st.session_state.admin_prev_task]

# 페이지 배치
st.title("관리자페이지", anchor=False)
left, middle, right = st.columns([1, 2, 4], gap="medium")

with left:
    st.button("logout", on_click=Session.sign_out)
    current_task = st.radio("작업 종류", list(TASKS), key="admin_task")
    if current_task != st.session_state.admin_prev_task:  # 작업 종류를 바꾸면 이전 작업 결과 메시지를 지운다
        st.session_state.admin_result = None
        st.session_state.admin_prev_task = current_task
        action = st.session_state.admin_action[current_task]

with middle:
    for name in TASKS[current_task]:
        st.button(name, key=f"action_{name}", on_click=_select_action, args=(current_task, name),
                  type="primary" if name == action else "secondary", width="stretch")
    st.divider()

VIEWS[action](middle, right)
