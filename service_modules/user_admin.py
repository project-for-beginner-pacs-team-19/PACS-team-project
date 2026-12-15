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

from service_modules.audit import log_admin_action
from service_modules import db
from service_modules.session import Session

logger = logging.getLogger(__name__)

# admin: 계정·현황 관리 / radiographer: 영상 등록(DICOM 업로드) / doctor: 판독
ROLES = {"admin": "관리자", "radiographer": "방사선사", "doctor": "판독의"}
MIN_PASSWORD_LENGTH = 10
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AdminError(Exception):
    """관리 작업 실패. message는 화면에 그대로 보여줄 문구."""

    def __init__(self, message):
        self.message = message
        super().__init__(message)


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


def _check_not_self(actor, uid, what):
    if uid == actor.uid:
        raise AdminError(f"자기 자신의 계정은 {what}할 수 없습니다.")


def create_user(actor, email, password, name, role):
    email = (email or "").strip()
    name = (name or "").strip()
    if not EMAIL_RE.match(email):
        raise AdminError("이메일 형식이 올바르지 않습니다.")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise AdminError(f"비밀번호는 {MIN_PASSWORD_LENGTH}자 이상이어야 합니다.")
    if role not in ROLES:
        raise AdminError("허용되지 않은 역할입니다.")
    if not name:
        raise AdminError("이름을 입력해 주세요.")

    db.init_firebase()
    try:
        user = auth.create_user(email=email, password=password, display_name=name)
    except auth.EmailAlreadyExistsError:
        raise AdminError("이미 사용 중인 이메일입니다.")
    except ValueError as e:
        raise AdminError(f"입력값이 올바르지 않습니다: {e}")
    except firebase_exceptions.FirebaseError:
        raise AdminError("계정 생성 중 오류가 발생했습니다.")

    try:
        db.create_user_profile(user.uid, name, role, created_by=actor.uid)
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        # 프로필 없이 Auth 계정만 남지 않도록 되돌린다.
        auth.delete_user(user.uid)
        raise AdminError("사용자 정보를 저장하지 못했습니다. 계정 생성을 취소했습니다.")

    log_admin_action(actor, "create_user", user.uid, email, {"role": role, "name": name})
    list_users.clear()
    return user.uid


def set_disabled(actor, uid, disabled):
    what = "비활성화" if disabled else "활성화"
    _check_not_self(actor, uid, what)
    db.init_firebase()
    try:
        user = auth.update_user(uid, disabled=disabled)
        if disabled:
            auth.revoke_refresh_tokens(uid)  # 이미 로그인된 세션도 다음 재검증 때 끊긴다.
    except auth.UserNotFoundError:
        raise AdminError("존재하지 않는 사용자입니다.")
    except firebase_exceptions.FirebaseError:
        raise AdminError(f"{what} 중 오류가 발생했습니다.")

    log_admin_action(actor, "disable_user" if disabled else "enable_user", uid, user.email)
    list_users.clear()


def delete_user(actor, uid):
    """Auth 계정과 users 문서를 모두 삭제한다. 로그에는 uid와 이메일만 남는다."""
    _check_not_self(actor, uid, "삭제")
    db.init_firebase()
    email = None
    try:
        email = auth.get_user(uid).email
        auth.delete_user(uid)
    except auth.UserNotFoundError:
        pass  # Auth 계정이 이미 없으면 문서만 정리한다.
    except firebase_exceptions.FirebaseError:
        raise AdminError("계정 삭제 중 오류가 발생했습니다.")

    try:
        db.delete_user_profile(uid)
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        raise AdminError("계정은 삭제했지만 사용자 정보 문서를 지우지 못했습니다.")

    log_admin_action(actor, "delete_user", uid, email)
    list_users.clear()


# ---------------------------------------------------------------- 관리자 화면용 조회·변경
# 조회 함수: 화면에 바로 넣을 수 있는 행(dict) 목록을 반환. 불러오기에 실패하면 None.
# 변경 함수: 실행 직전에 관리자 권한을 Firebase에 즉시 다시 확인(force=True)하고,
#           {"ok": bool, "message": str} 를 반환한다.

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
