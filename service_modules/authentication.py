"""로그인, 세션 검증, 로그아웃, 권한 확인.

세션은 st.session_state.session 에 dict로 저장한다.
    uid, email          : 사용자 식별 정보
    id_token            : Firebase ID 토큰 (JWT, 1시간)
    refresh_token       : id_token 갱신용 토큰
    expires_at          : id_token 만료 시각 (time.time() 기준)
    profile             : Firestore users/{uid} 문서 (role 등)
    last_verified       : 마지막으로 Firebase에 재검증한 시각
    last_activity       : 마지막 사용자 조작 시각 (자동 로그아웃 기준)
"""

import logging
import time
import requests
import streamlit as st
from firebase_admin import auth
from firebase_admin import exceptions as firebase_exceptions
from google.api_core import exceptions as google_exceptions
from service_modules.audit import log_login
from service_modules.db import get_user, init_firebase

logger = logging.getLogger(__name__)

SIGN_IN_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
REFRESH_URL = "https://securetoken.googleapis.com/v1/token"

IDLE_TIMEOUT = 30 * 60  # 이 시간 동안 조작이 없으면 로그아웃
VERIFY_INTERVAL = 5 * 60  # 이 간격마다 토큰, 계정 상태, 역할을 다시 확인
REFRESH_MARGIN = 60  # 토큰 만료 이 시간 전부터 미리 갱신
WATCH_INTERVAL = 30  # 조작이 없어도 이 간격마다 세션을 확인

REQUIRED_KEYS = (
    "uid", "email", "id_token", "refresh_token",
    "expires_at", "profile", "last_verified", "last_activity",
)

# 로그인 실패 코드 → 사용자에게 보여줄 메시지
_SIGN_IN_MESSAGES = {
    "INVALID_CREDENTIALS": "이메일 또는 비밀번호가 틀렸습니다.",
    "TOO_MANY_ATTEMPTS": "로그인 시도가 너무 많습니다. 잠시 후 다시 시도해 주세요.",
    "USER_DISABLED": "사용이 중지된 계정입니다. 관리자에게 문의하세요.",
    "PASSWORD_POLICY": "비밀번호 정책이 변경되었습니다. 관리자에게 문의하세요.",
    "NO_PROFILE": "등록되지 않은 사용자입니다. 관리자에게 문의하세요.",
    "NETWORK": "네트워크에 문제가 있습니다. 잠시 후 다시 시도해 주세요.",
    "UNKNOWN": "일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
}

# Firebase 에러 메시지 → 내부 코드
_FIREBASE_SIGN_IN_ERRORS = {
    "INVALID_LOGIN_CREDENTIALS": "INVALID_CREDENTIALS",
    "EMAIL_NOT_FOUND": "INVALID_CREDENTIALS",
    "INVALID_PASSWORD": "INVALID_CREDENTIALS",
    "INVALID_EMAIL": "INVALID_CREDENTIALS",
    "MISSING_PASSWORD": "INVALID_CREDENTIALS",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "TOO_MANY_ATTEMPTS",
    "USER_DISABLED": "USER_DISABLED",
    "PASSWORD_DOES_NOT_MEET_REQUIREMENTS": "PASSWORD_POLICY",
}


class AuthError(Exception):
    """로그인 실패. code로 원인을, message로 화면에 보여줄 문구를 제공한다."""

    def __init__(self, code):
        self.code = code
        self.message = _SIGN_IN_MESSAGES.get(code, _SIGN_IN_MESSAGES["UNKNOWN"])
        super().__init__(code)


class _InvalidSession(Exception):
    """세션을 더 이상 쓸 수 없음 (만료, 강제 로그아웃, 비활성화, 삭제 등)."""


class _TransientError(Exception):
    """일시적인 통신 문제. 세션을 버리지 않고 다음에 다시 확인한다."""


def _firebase_error_code(res):
    """Firebase REST 에러 응답에서 'TOO_MANY_ATTEMPTS_TRY_LATER' 같은 코드만 꺼낸다."""
    try:
        message = res.json().get("error", {}).get("message", "")
    except ValueError:
        return ""
    return message.split(" ")[0].split(":")[0]


# ---------------------------------------------------------------- 로그인 / 로그아웃

def sign_in(email, password):
    """이메일과 비밀번호로 로그인하고 새 세션을 반환한다. 실패하면 AuthError."""
    try:
        res = requests.post(
            SIGN_IN_URL,
            params={"key": st.secrets["firebase"]["api_key"]},
            json={"email": email.strip(), "password": password, "returnSecureToken": True},
            timeout=10,
        )
    except requests.RequestException:
        log_login(email, False, reason="NETWORK")
        raise AuthError("NETWORK")

    if res.status_code != 200:
        firebase_code = _firebase_error_code(res)
        code = _FIREBASE_SIGN_IN_ERRORS.get(firebase_code, "UNKNOWN")
        if code == "UNKNOWN":
            # API 키 오류 같은 설정 문제. 비밀번호나 토큰은 기록하지 않는다.
            logger.warning("sign-in failed: status=%s code=%s", res.status_code, firebase_code)
        log_login(email, False, reason=firebase_code or code)
        raise AuthError(code)

    data = res.json()
    try:
        profile = get_user(data["localId"])
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        log_login(email, False, uid=data["localId"], reason="PROFILE_READ_FAILED")
        raise AuthError("UNKNOWN")
    if profile is None:
        log_login(email, False, uid=data["localId"], reason="NO_PROFILE")
        raise AuthError("NO_PROFILE")

    log_login(data["email"], True, uid=data["localId"])
    now = time.time()
    return {
        "uid": data["localId"],
        "email": data["email"],
        "id_token": data["idToken"],
        "refresh_token": data["refreshToken"],
        "expires_at": now + int(data["expiresIn"]),
        "profile": profile,
        "last_verified": now,
        "last_activity": now,
    }


def sign_out():
    """현재 탭의 세션을 지운다. (다른 기기의 세션까지 끊으려면 auth.revoke_refresh_tokens)"""
    st.session_state.session = None


# ---------------------------------------------------------------- 세션 검증

def _refresh_tokens(session):
    """refresh_token으로 id_token을 새로 받는다."""
    try:
        res = requests.post(
            REFRESH_URL,
            params={"key": st.secrets["firebase"]["api_key"]},
            data={"grant_type": "refresh_token", "refresh_token": session["refresh_token"]},
            timeout=10,
        )
    except requests.RequestException:
        raise _TransientError()

    if 400 <= res.status_code < 500:
        # TOKEN_EXPIRED(강제 로그아웃, 비밀번호 변경), USER_DISABLED, USER_NOT_FOUND 등
        raise _InvalidSession()
    if res.status_code != 200:
        raise _TransientError()

    # 갱신 API는 로그인 API와 달리 필드 이름이 밑줄 형식이다.
    data = res.json()
    session["id_token"] = data["id_token"]
    session["refresh_token"] = data["refresh_token"]
    session["expires_at"] = time.time() + int(data["expires_in"])


def _verify_with_firebase(session):
    """토큰을 갱신(필요 시)하고, 계정 상태와 역할을 Firebase에서 다시 확인한다."""
    init_firebase()

    if time.time() > session["expires_at"] - REFRESH_MARGIN:
        _refresh_tokens(session)

    try:
        # 서명, 만료, 프로젝트 확인 + 강제 로그아웃, 비활성화, 삭제 여부 확인
        claims = auth.verify_id_token(session["id_token"], check_revoked=True)
    except (auth.InvalidIdTokenError, auth.UserDisabledError, auth.UserNotFoundError):
        raise _InvalidSession()
    except (auth.CertificateFetchError, firebase_exceptions.FirebaseError):
        raise _TransientError()

    if claims["uid"] != session["uid"]:
        raise _InvalidSession()

    try:
        profile = get_user(session["uid"])
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        raise _TransientError()
    if profile is None:
        raise _InvalidSession()

    session["email"] = claims.get("email", session["email"])
    session["profile"] = profile
    session["last_verified"] = time.time()


def validate_session(session, touch=True, force=False):
    """세션이 유효하면 (갱신된) 세션을, 아니면 None을 반환한다.

    touch: 사용자 조작으로 실행된 경우 True. 자동 확인(fragment)에서는 False로 호출해
           자동 로그아웃 시간이 늘어나지 않게 한다.
    force: True면 재검증 간격과 상관없이 즉시 Firebase에 확인한다. (관리자 작업 직전 등)
    """
    if not isinstance(session, dict) or any(session.get(k) is None for k in REQUIRED_KEYS):
        return None

    now = time.time()

    if now - session["last_activity"] > IDLE_TIMEOUT:
        return None
    if touch:
        session["last_activity"] = now

    needs_verify = (
        force
        or now - session["last_verified"] >= VERIFY_INTERVAL
        or now > session["expires_at"] - REFRESH_MARGIN
    )
    if not needs_verify:
        return session

    try:
        _verify_with_firebase(session)
    except _InvalidSession:
        return None
    except _TransientError:
        # 통신 문제로 확인하지 못함. 토큰이 아직 살아 있으면 유지하고 다음에 다시 확인한다.
        if force or now >= session["expires_at"]:
            return None
        logger.warning("session revalidation skipped: transient error")
    return session


def get_role(session):
    if not session:
        return None
    return session.get("profile", {}).get("role", "user")


# ---------------------------------------------------------------- 화면용 도우미

@st.fragment(run_every=WATCH_INTERVAL)
def session_watcher():
    """조작이 없어도 주기적으로 세션을 확인한다.
    무효가 되거나 역할이 바뀌면 앱 전체를 다시 실행해서 app.py가 페이지를 다시 정하게 한다.
    """
    session = st.session_state.get("session")
    if session is None:
        return
    old_role = get_role(session)
    session = validate_session(session, touch=False)
    st.session_state.session = session
    if session is None or get_role(session) != old_role:
        st.rerun()


def require_role(*roles, force=False):
    """페이지 맨 위에서 호출한다. 권한이 없으면 페이지 실행을 멈춘다.

    force=True면 즉시 Firebase에 다시 확인한다. 계정 생성, 역할 변경 같은
    중요한 작업 직전에는 force=True로 다시 호출할 것.
    """
    session = validate_session(st.session_state.get("session"), force=force)
    st.session_state.session = session
    if session is None:
        st.rerun()
    if get_role(session) not in roles:
        st.error("접근 권한이 없습니다.")
        st.stop()
    return session


def require_admin(force=False):
    return require_role("admin", force=force)
