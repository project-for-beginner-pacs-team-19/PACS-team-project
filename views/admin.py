import logging
import pathlib
import streamlit as st
from service_modules.audit import list_admin_logs, list_login_logs
from service_modules.session import Session
from service_modules.dicom_store import list_recent_studies
from service_modules import reading
from service_modules.reading import COMPLETED, READING, STATUS_NAMES, WAITING, status_of
from service_modules.user_admin import (
    MIN_PASSWORD_LENGTH,
    ROLES,
    AdminError,
    create_user,
    delete_user,
    list_users,
    set_disabled,
)

logger = logging.getLogger(__name__)

css_path = pathlib.Path(__file__).resolve().parent.parent / "css" / "admin.css"
css = css_path.read_text(encoding="utf-8")
st.html(f"<style>{css}</style>")

Session.require_admin()
me = Session.actor()
st.title("관리자페이지", anchor=False)
st.button("logout", on_click= Session.sign_out)

# ================================================================ 기능
# 화면 코드는 맨 아래 '화면' 구역에 있다.
#
# 조회 함수   : 화면에 바로 넣을 수 있는 행(dict) 목록을 반환. 불러오기에 실패하면 None.
# 변경 함수   : 실행 직전에 관리자 권한을 Firebase에 즉시 다시 확인(force=True)하고,
#              {"ok": bool, "message": str} 를 반환한다.

ACTION_NAMES = {
    "create_user": "계정 생성",
    "disable_user": "비활성화",
    "enable_user": "활성화",
    "delete_user": "계정 삭제",
    "dicom_upload": "DICOM 업로드",
}
DETAIL_NAMES = {"role": "역할", "name": "이름", "saved": "저장", "duplicate": "중복", "failed": "실패"}


# ---------------------------------------------------------------- 사용자 관리

def get_users(query="", roles=None, status="전체"):
    """사용자 목록.
    roles : ["admin", "doctor", ...] 중 고른 역할만 (None이면 전체)
    status: "전체" / "활성" / "비활성"
    """
    try:
        users = list_users()
    except Exception:
        logger.exception("admin page: failed to load users")
        return None

    rows = []
    for u in users:
        if roles and u["role"] not in roles:
            continue
        if status != "전체" and u["disabled"] != (status == "비활성"):
            continue

        if not u["has_profile"]:
            role_name = "(정보 없음)"
        else:
            role_name = ROLES.get(u["role"], u["role"] or "-")

        row = {
            "이메일": u["email"],
            "이름": u["name"],
            "역할": role_name,
            "상태": "비활성" if u["disabled"] else "활성",
            "생성일": u["created_at"],
            "최근 로그인": u["last_sign_in"],
            "UID": u["uid"],
        }
        row_text = " ".join(str(v) for v in row.values()).lower()
        if query and query.lower() not in row_text:
            continue
        rows.append(row)
    return rows


def get_manageable_users():
    """비활성화/삭제 대상으로 고를 수 있는 사용자 (자기 자신 제외). {uid: 사용자 dict}"""
    try:
        users = list_users()
    except Exception:
        logger.exception("admin page: failed to load users")
        return None
    return {u["uid"]: u for u in users if u["uid"] != me.uid}


def do_create_user(email, name, role, password, password_check):
    if password != password_check:
        return {"ok": False, "message": "비밀번호가 일치하지 않습니다."}
    Session.require_admin(force=True)
    actor = Session.actor()
    try:
        create_user(actor, email, password, name, role)
    except AdminError as e:
        return {"ok": False, "message": e.message}
    return {"ok": True, "message": f"{email.strip()} 계정을 만들었습니다."}


def do_set_disabled(uid, disabled):
    label = "비활성화" if disabled else "활성화"
    Session.require_admin(force=True)
    actor = Session.actor()
    try:
        set_disabled(actor, uid, disabled)
    except AdminError as e:
        return {"ok": False, "message": e.message}
    return {"ok": True, "message": f"계정을 {label}했습니다."}


def do_delete_user(uid, confirm_email, target_email):
    """confirm_email: 실수 방지용으로 사용자가 직접 입력한 이메일. target_email과 같아야 삭제한다."""
    if (confirm_email or "").strip() != target_email:
        return {"ok": False, "message": "입력한 이메일이 삭제할 계정과 다릅니다."}
    Session.require_admin(force=True)
    actor = Session.actor()
    try:
        delete_user(actor, uid)
    except AdminError as e:
        return {"ok": False, "message": e.message}
    return {"ok": True, "message": f"{target_email} 계정을 삭제했습니다."}


# ---------------------------------------------------------------- 로그

def get_admin_logs(limit=100, query=""):
    try:
        logs = list_admin_logs(limit)
    except Exception:
        logger.exception("admin page: failed to load admin logs")
        return None

    rows = []
    for log in logs:
        at = log.get("at")
        if at is not None:
            at = at.astimezone()

        detail_parts = []
        for key, value in (log.get("detail") or {}).items():
            if key == "role":
                value = ROLES.get(value, value)
            detail_parts.append(f"{DETAIL_NAMES.get(key, key)}: {value}")

        row = {
            "시각": at,
            "관리자": log.get("actor_email"),
            "작업": ACTION_NAMES.get(log.get("action"), log.get("action")),
            "대상": log.get("target_email") or "",
            "상세": ", ".join(detail_parts),
            "대상 UID": log.get("target_uid") or "",
        }
        row_text = " ".join(str(v) for v in row.values()).lower()
        if query and query.lower() not in row_text:
            continue
        rows.append(row)
    return rows


def get_login_logs(limit=100, query=""):
    try:
        logs = list_login_logs(limit)
    except Exception:
        logger.exception("admin page: failed to load login logs")
        return None

    rows = []
    for log in logs:
        at = log.get("at")
        if at is not None:
            at = at.astimezone()

        row = {
            "시각": at,
            "이메일": log.get("email"),
            "결과": "성공" if log.get("success") else "실패",
            "사유": log.get("reason") or "",
            "UID": log.get("uid") or "",
        }
        row_text = " ".join(str(v) for v in row.values()).lower()
        if query and query.lower() not in row_text:
            continue
        rows.append(row)
    return rows


# ---------------------------------------------------------------- DICOM (업로드는 방사선사 페이지, 여기서는 현황 조회만)

def get_recent_studies(limit=50, query=""):
    try:
        studies = list_recent_studies(limit)
    except Exception:
        logger.exception("admin page: failed to load studies")
        return None

    rows = []
    for s in studies:
        updated_at = s.get("updated_at")
        if updated_at is not None:
            updated_at = updated_at.astimezone()

        row = {
            "환자 ID": s.get("patient_id", ""),
            "환자명": s.get("patient_name", ""),
            "검사일": s.get("study_date", ""),
            "모달리티": ", ".join(s.get("modalities", [])),
            "설명": s.get("description", ""),
            "시리즈 수": s.get("num_series", 0),
            "영상 수": s.get("num_instances", 0),
            "최근 업로드": updated_at,
            "Study UID": s["study_uid"],
        }
        row_text = " ".join(str(v) for v in row.values()).lower()
        if query and query.lower() not in row_text:
            continue
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 판독 현황 (판독 배정은 판독의가 스스로 시작, 관리자는 잠금 해제만)

def get_reading_studies(limit=50, statuses=None, query=""):
    """검사별 판독 상태 행. statuses: [WAITING, READING, COMPLETED] 중 고른 상태만 (None이면 전체)."""
    try:
        studies = list_recent_studies(limit)
    except Exception:
        logger.exception("admin page: failed to load studies")
        return None

    rows = []
    for s in studies:
        status = status_of(s)
        if statuses and status not in statuses:
            continue

        started_at = None
        if status == READING and s.get("read_started_at") is not None:
            started_at = s["read_started_at"].astimezone()
        completed_at = None
        if status == COMPLETED and s.get("read_completed_at") is not None:
            completed_at = s["read_completed_at"].astimezone()

        row = {
            "판독 상태": STATUS_NAMES[status],
            "판독의": s.get("reader_email") or "",
            "판독 시작": started_at,
            "판독 완료": completed_at,
            "환자 ID": s.get("patient_id", ""),
            "환자명": s.get("patient_name", ""),
            "검사일": s.get("study_date", ""),
            "모달리티": ", ".join(s.get("modalities", [])),
            "설명": s.get("description", ""),
            "UID": s["study_uid"],
        }
        row_text = " ".join(str(v) for v in row.values()).lower()
        if query and query.lower() not in row_text:
            continue
        rows.append(row)
    return rows


def get_status_history(study_uid):
    try:
        history = reading.list_status_history(study_uid)
    except Exception:
        logger.exception("admin page: failed to load status history")
        return None

    rows = []
    for h in history:
        at = h.get("at")
        if at is not None:
            at = at.astimezone()

        rows.append({
            "시각": at,
            "작업": reading.ACTION_NAMES.get(h.get("action"), h.get("action")),
            "상태": STATUS_NAMES.get(h.get("to_status"), h.get("to_status") or ""),
            "실행자": h.get("actor_email") or "",
            "사유": h.get("reason") or "",
        })
    return rows


def do_force_release(study_uid, reason):
    Session.require_admin(force=True)
    actor = Session.actor()
    try:
        reading.force_release(study_uid, actor, reason)
    except reading.ReadingError as e:
        return {"ok": False, "message": e.message}
    return {"ok": True, "message": "판독 잠금을 해제했습니다. 검사가 판독 대기로 돌아갔습니다."}


# ================================================================ 화면
# 왼쪽: 작업 종류 선택 / 가운데: 기능 버튼과 입력 / 오른쪽: 조회 결과

TASKS = {
    "사용자 관리": ["사용자 조회", "계정 생성"],
    "로그": ["관리자 작업 로그", "로그인 기록"],
    "DICOM": ["업로드 내역"],
    "판독": ["판독 현황"],
}
LOG_LIMITS = [50, 100, 300, 1000]

st.session_state.setdefault("admin_action", {task: actions[0] for task, actions in TASKS.items()})
st.session_state.setdefault("admin_result", None)
st.session_state.setdefault("admin_nonce", 0)  # 작업 성공 후 입력 위젯을 비우기 위한 키 접미사
st.session_state.setdefault("admin_prev_task", None)  # 작업 종류가 바뀌었는지 알기 위한 직전 선택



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
    users = get_manageable_users()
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


VIEWS = {
    "사용자 조회": view_user_list,
    "계정 생성": view_create_user,
    "관리자 작업 로그": view_admin_logs,
    "로그인 기록": view_login_logs,
    "업로드 내역": view_recent_studies,
    "판독 현황": view_reading_status,
}

# ---------------------------------------------------------------- 배치

left, middle, right = st.columns([1, 2, 4], gap="medium")

with left:
    task = st.radio("작업 종류", list(TASKS), key="admin_task")
    if task != st.session_state.admin_prev_task:  # 작업 종류를 바꾸면 이전 작업 결과 메시지를 지운다
        st.session_state.admin_result = None
        st.session_state.admin_prev_task = task

action = st.session_state.admin_action.setdefault(task, TASKS[task][0])  # 새로 추가된 작업 종류 대비
with middle:
    for name in TASKS[task]:
        st.button(name, key=f"action_{name}", on_click=_select_action, args=(task, name),
                  type="primary" if name == action else "secondary", width="stretch")
        def _select_action(task, action):
            st.session_state.admin_action[task] = action
            st.session_state.admin_result = None
    st.divider()

VIEWS[action](middle, right)
