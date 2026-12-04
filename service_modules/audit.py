"""감사 로그.

admin_logs : 관리자 작업 (계정 생성/비활성화/활성화/삭제, DICOM 업로드)
login_logs : 로그인 성공/실패 기록

로그 기록이 실패해도 본래 작업(로그인, 계정 관리 등)은 막지 않는다.
"""

import logging

from firebase_admin import firestore
from google.api_core import exceptions as google_exceptions

from service_modules.db import get_db

logger = logging.getLogger(__name__)

ADMIN_LOGS = "admin_logs"
LOGIN_LOGS = "login_logs"

MAX_EMAIL_LENGTH = 254


def _write(collection, data):
    try:
        get_db().collection(collection).add({**data, "at": firestore.SERVER_TIMESTAMP})
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        logger.exception("failed to write %s", collection)


def log_admin_action(actor, action, target_uid=None, target_email=None, detail=None):
    """actor: 작업한 관리자의 세션(dict)."""
    _write(ADMIN_LOGS, {
        "actor_uid": actor["uid"],
        "actor_email": actor["email"],
        "action": action,
        "target_uid": target_uid,
        "target_email": target_email,
        "detail": detail or {},
    })


def log_login(email, success, uid=None, reason=None):
    """비밀번호는 절대 기록하지 않는다."""
    _write(LOGIN_LOGS, {
        "email": (email or "").strip()[:MAX_EMAIL_LENGTH],
        "uid": uid,
        "success": success,
        "reason": reason,
    })


def list_logs(collection, limit=100):
    """최근 로그부터 limit개를 반환한다."""
    query = (
        get_db().collection(collection)
        .order_by("at", direction=firestore.Query.DESCENDING)
        .limit(limit)
    )
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]
