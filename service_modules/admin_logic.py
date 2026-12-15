"""관리자용 사용자 관리: 목록 조회, 계정 생성, 활성/비활성, 삭제.

Firebase Auth 계정과 Firestore users/{uid} 문서를 함께 관리한다.
모든 변경 작업은 admin_logs에 기록한다.
"""

import logging
import re
from datetime import datetime

import streamlit as st
from firebase_admin import auth
from firebase_admin import exceptions as firebase_exceptions
from google.api_core import exceptions as google_exceptions

from service_modules import db, reading
from service_modules.audit import log_admin_action
from service_modules.dicom_store import list_recent_studies
from service_modules.session import Session

logger = logging.getLogger(__name__)

# admin: 계정·현황 관리 / radiographer: 영상 등록(DICOM 업로드) / doctor: 판독
ROLES = {"admin": "관리자", "radiographer": "방사선사", "doctor": "판독의"}
MIN_PASSWORD_LENGTH = 10
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _ms_to_datetime(ms):
    return datetime.fromtimestamp(ms / 1000) if ms else None


@st.cache_data(ttl=60, show_spinner=False)
def list_users():
    """Auth 계정 + Firestore 프로필을 합친 사용자 목록. 변경 작업 후에는 캐시를 비운다."""
    db.init_firebase()
    profiles = db.list_user_profiles()
    rows = []
    for user in auth.list_users().iterate_all():
        profile = profiles.get(user.uid)
        rows.append({
            "uid": user.uid,
            "email": user.email or "",
            "name": (profile or {}).get("name", ""),
            "role": (profile or {}).get("role"),
            "has_profile": profile is not None,
            "disabled": user.disabled,
            "created_at": _ms_to_datetime(user.user_metadata.creation_timestamp),
            "last_sign_in": _ms_to_datetime(user.user_metadata.last_sign_in_timestamp),
        })
    rows.sort(key=lambda r: r["email"])
    return rows


# ---------------------------------------------------------------- 관리자 화면용 변경
# 실행 직전에 관리자 권한을 Firebase에 즉시 다시 확인(force=True)하고,
# {"ok": bool, "message": str} 를 반환한다. message는 화면에 그대로 보여줄 문구.

def create_user(email, name, role, password, password_check):
    if password != password_check:
        return {"ok": False, "message": "비밀번호가 일치하지 않습니다."}
    Session.require_admin(force=True)
    actor = Session.actor()

    email = (email or "").strip()
    name = (name or "").strip()
    if not EMAIL_RE.match(email):
        return {"ok": False, "message": "이메일 형식이 올바르지 않습니다."}
    if len(password or "") < MIN_PASSWORD_LENGTH:
        return {"ok": False, "message": f"비밀번호는 {MIN_PASSWORD_LENGTH}자 이상이어야 합니다."}
    if role not in ROLES:
        return {"ok": False, "message": "허용되지 않은 역할입니다."}
    if not name:
        return {"ok": False, "message": "이름을 입력해 주세요."}

    db.init_firebase()
    try:
        user = auth.create_user(email=email, password=password, display_name=name)
    except auth.EmailAlreadyExistsError:
        return {"ok": False, "message": "이미 사용 중인 이메일입니다."}
    except ValueError as e:
        return {"ok": False, "message": f"입력값이 올바르지 않습니다: {e}"}
    except firebase_exceptions.FirebaseError:
        return {"ok": False, "message": "계정 생성 중 오류가 발생했습니다."}

    try:
        db.create_user_profile(user.uid, name, role, created_by=actor.uid)
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        # 프로필 없이 Auth 계정만 남지 않도록 되돌린다.
        auth.delete_user(user.uid)
        return {"ok": False, "message": "사용자 정보를 저장하지 못했습니다. 계정 생성을 취소했습니다."}

    log_admin_action(actor, "create_user", user.uid, email, {"role": role, "name": name})
    list_users.clear()
    return {"ok": True, "message": f"{email} 계정을 만들었습니다."}


def set_disabled(uid, disabled):
    label = "비활성화" if disabled else "활성화"
    Session.require_admin(force=True)
    actor = Session.actor()
    if uid == actor.uid:
        return {"ok": False, "message": f"자기 자신의 계정은 {label}할 수 없습니다."}

    db.init_firebase()
    try:
        user = auth.update_user(uid, disabled=disabled)
        if disabled:
            auth.revoke_refresh_tokens(uid)  # 이미 로그인된 세션도 다음 재검증 때 끊긴다.
    except auth.UserNotFoundError:
        return {"ok": False, "message": "존재하지 않는 사용자입니다."}
    except firebase_exceptions.FirebaseError:
        return {"ok": False, "message": f"{label} 중 오류가 발생했습니다."}

    log_admin_action(actor, "disable_user" if disabled else "enable_user", uid, user.email)
    list_users.clear()
    return {"ok": True, "message": f"계정을 {label}했습니다."}


def delete_user(uid, confirm_email, target_email):
    """Auth 계정과 users 문서를 모두 삭제한다. 로그에는 uid와 이메일만 남는다.
    confirm_email: 실수 방지용으로 사용자가 직접 입력한 이메일. target_email과 같아야 삭제한다."""
    if (confirm_email or "").strip() != target_email:
        return {"ok": False, "message": "입력한 이메일이 삭제할 계정과 다릅니다."}
    Session.require_admin(force=True)
    actor = Session.actor()
    if uid == actor.uid:
        return {"ok": False, "message": "자기 자신의 계정은 삭제할 수 없습니다."}

    db.init_firebase()
    email = None
    try:
        email = auth.get_user(uid).email
        auth.delete_user(uid)
    except auth.UserNotFoundError:
        pass  # Auth 계정이 이미 없으면 문서만 정리한다.
    except firebase_exceptions.FirebaseError:
        return {"ok": False, "message": "계정 삭제 중 오류가 발생했습니다."}

    try:
        db.delete_user_profile(uid)
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        return {"ok": False, "message": "계정은 삭제했지만 사용자 정보 문서를 지우지 못했습니다."}

    log_admin_action(actor, "delete_user", uid, email)
    list_users.clear()
    return {"ok": True, "message": f"{target_email} 계정을 삭제했습니다."}


# ---------------------------------------------------------------- 관리자 화면용 조회
# 화면에 바로 넣을 수 있는 행(dict) 목록을 반환. 불러오기에 실패하면 None.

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


def get_manageable_users(actor):
    """비활성화/삭제 대상으로 고를 수 있는 사용자 (actor 자신 제외). {uid: 사용자 dict}"""
    try:
        users = list_users()
    except Exception:
        logger.exception("admin page: failed to load users")
        return None
    return {u["uid"]: u for u in users if u["uid"] != actor.uid}


# ---------------------------------------------------------------- 로그 조회 (audit)

ACTION_NAMES = {
    "create_user": "계정 생성",
    "disable_user": "비활성화",
    "enable_user": "활성화",
    "delete_user": "계정 삭제",
    "dicom_upload": "DICOM 업로드",
}
DETAIL_NAMES = {"role": "역할", "name": "이름", "saved": "저장", "duplicate": "중복", "failed": "실패"}


def get_admin_logs(limit=100, query=""):
    try:
        logs = db.list_logs(db.ADMIN_LOGS, limit)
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
        logs = db.list_logs(db.LOGIN_LOGS, limit)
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


# ---------------------------------------------------------------- 업로드 내역 조회 (dicom_store)

def get_recent_studies(limit=50, query=""):
    """업로드 내역 행 목록."""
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


# ---------------------------------------------------------------- 판독 현황 조회·잠금 해제 (reading)

def get_reading_studies(limit=50, statuses=None, query=""):
    """검사별 판독 상태 행. statuses: [WAITING, READING, COMPLETED] 중 고른 상태만 (None이면 전체)."""
    try:
        studies = list_recent_studies(limit)
    except Exception:
        logger.exception("admin page: failed to load studies")
        return None

    rows = []
    for s in studies:
        status = reading.status_of(s)
        if statuses and status not in statuses:
            continue

        started_at = None
        if status == reading.READING and s.get("read_started_at") is not None:
            started_at = s["read_started_at"].astimezone()
        completed_at = None
        if status == reading.COMPLETED and s.get("read_completed_at") is not None:
            completed_at = s["read_completed_at"].astimezone()

        row = {
            "판독 상태": reading.STATUS_NAMES[status],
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
            "상태": reading.STATUS_NAMES.get(h.get("to_status"), h.get("to_status") or ""),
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
