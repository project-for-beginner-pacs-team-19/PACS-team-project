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

def list_admin_logs(limit=100):
    """최근 로그부터 limit개를 반환한다. collection: ADMIN_LOGS 또는 LOGIN_LOGS"""
    return db.list_logs(db.ADMIN_LOGS, limit)

def list_login_logs(limit=100):
    """최근 로그부터 limit개를 반환한다. collection: ADMIN_LOGS 또는 LOGIN_LOGS"""
    return db.list_logs(db.LOGIN_LOGS, limit)
