"""감사 로그.

admin_logs : 관리자 작업 (계정 생성/비활성화/활성화/삭제, DICOM 업로드)
login_logs : 로그인 성공/실패 기록

로그 기록이 실패해도 본래 작업(로그인, 계정 관리 등)은 막지 않는다.
"""

import logging

from google.api_core import exceptions as google_exceptions

from service_modules import db

logger = logging.getLogger(__name__)

ADMIN_LOGS = db.ADMIN_LOGS
LOGIN_LOGS = db.LOGIN_LOGS

MAX_EMAIL_LENGTH = 254

def log_admin_action(actor, action, target_uid=None, target_email=None, detail=None):
    try:
        """actor: 작업한 관리자의 Actor."""
        db.add_admin_log({
            "actor_uid": actor.uid,
            "actor_email": actor.email,
            "action": action,
            "target_uid": target_uid,
            "target_email": target_email,
            "detail": detail or {},
        })
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        logger.exception("failed to write admin log")

def log_login(email, success, uid=None, reason=None):
    try:
        """비밀번호는 절대 기록하지 않는다."""
        db.add_login_log({
            "email": (email or "").strip()[:MAX_EMAIL_LENGTH],
            "uid": uid,
            "success": success,
            "reason": reason,
        })
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        logger.exception("failed to write login log")


# ---------------------------------------------------------------- 관리자 화면용 조회
# 화면에 바로 넣을 수 있는 행(dict) 목록을 반환. 불러오기에 실패하면 None.

ACTION_NAMES = {
    "create_user": "계정 생성",
    "disable_user": "비활성화",
    "enable_user": "활성화",
    "delete_user": "계정 삭제",
    "dicom_upload": "DICOM 업로드",
}
DETAIL_NAMES = {"role": "역할", "name": "이름", "saved": "저장", "duplicate": "중복", "failed": "실패"}


def get_admin_logs(limit=100, query=""):
    # user_admin이 이 모듈을 import하므로, 서로 import가 물리지 않게 여기서 가져온다.
    from service_modules.user_admin import ROLES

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
