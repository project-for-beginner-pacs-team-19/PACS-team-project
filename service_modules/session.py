"""로그인 세션.

Session 객체 하나가 로그인한 사용자 한 명의 상태(토큰, 프로필, 활동 시각)와
그 상태를 다루는 동작(로그인, 토큰 갱신, 재검증)을 함께 가진다.

현재 탭의 세션은 st.session_state.session 에 Session 객체로 저장하고, 이 모듈 밖으로는 내보내지 않는다.
바깥 코드가 쓰는 것:
    Session.sign_in / sign_out             로그인·로그아웃
    Session.require_role / require_admin   페이지 가드 (권한이 없으면 페이지 실행을 멈춘다)
    Session.allowed                        콜백 가드 (콜백에서는 페이지를 멈출 수 없어 True/False로 답한다)
    Session.actor                          신원 getter: 서비스 함수·로그에 넘길 Actor(uid, email, get_role)
    Session.session_watcher                주기적 세션 확인
"""

import logging
import time
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Actor:
    """바깥에 내보내는 신원 정보. 토큰 등 세션 내부 상태는 담지 않는다."""
    uid: str
    email: str
    _role: str | None  # 역할이 없으면 None (어떤 페이지 권한도 없음). 읽을 때는 get_role

    @property
    def get_role(self):
        return self._role


@dataclass
class Session:
    #Session의 구성요소
    uid: str
    email: str
    id_token: str  # Firebase ID 토큰 (JWT, 1시간)
    refresh_token: str  # id_token 갱신용 토큰
    expires_at: float  # id_token 만료 시각 (time.time() 기준)
    profile: dict  # Firestore users/{uid} 문서 (role 등)
    last_verified: float  # 마지막으로 Firebase에 재검증한 시각
    last_activity: float  # 마지막 사용자 조작 시각 (자동 로그아웃 기준)

    #Session의 생성
    @classmethod
    def sign_in(cls, email, password):
        """이메일과 비밀번호로 로그인하고 현재 탭의 세션으로 저장한다. 실패하면 AuthError."""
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
            # 에러 메시지에서 'TOO_MANY_ATTEMPTS_TRY_LATER' 같은 코드만 꺼낸다.
            # JSON이 아닌 응답(게이트웨이 오류 등)이면 빈 코드로 처리한다.
            try:
                message = res.json().get("error", {}).get("message", "")
            except ValueError:
                message = ""
            firebase_code = message.split(" ")[0].split(":")[0]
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
        st.session_state.session = cls(
            uid=data["localId"],
            email=data["email"],
            id_token=data["idToken"],
            refresh_token=data["refreshToken"],
            expires_at=now + int(data["expiresIn"]),
            profile=profile,
            last_verified=now,
            last_activity=now,
        )

    #Session의 소멸
    @staticmethod
    def sign_out():
        """현재 탭의 세션을 지운다. (다른 기기의 세션까지 끊으려면 auth.revoke_refresh_tokens)"""
        st.session_state.session = None

    #신원 getter
    @staticmethod
    def actor():
        """현재 탭 사용자의 신원(Actor). 로그인하지 않았으면 None. 검증은 하지 않는다 (가드가 먼저 한다)."""
        session = st.session_state.session
        if session is None:
            return None
        return Actor(uid=session.uid, email=session.email, _role=session.get_role)

    #세션 유효성 검증(콜백용 가드)
    @staticmethod
    def allowed(*roles, touch=True, force=False):
        """세션이 유효하고, roles를 주었다면 그중 한 역할이면 True.

        세션이 무효면 세션을 지운다 (다음 실행에서 app.py가 로그인 화면으로 보낸다).
        force=True면 즉시 Firebase에 다시 확인한다. 데이터를 바꾸는 작업 직전에 쓸 것.
        """
        session = st.session_state.session
        if session is None:
            return False
        if not session.validate(touch=touch, force=force):
            Session.sign_out()
            return False
        return not roles or session.get_role in roles

    #세션 유효성 검증(반복적)
    @staticmethod
    @st.fragment(run_every=WATCH_INTERVAL)
    def session_watcher():
        """조작이 없어도 주기적으로 세션을 확인한다.
        무효가 되거나 역할이 바뀌면 앱 전체를 다시 실행해서 app.py가 페이지를 다시 정하게 한다.
        """
        session = st.session_state.session
        if session is None:
            return
        old_role = session.get_role
        if not Session.allowed(touch=False) or session.get_role != old_role:
            st.rerun()

    #세션 유효성 검증(페이지용 가드)
    @staticmethod
    def require_role(*roles, force=False):
        """페이지 맨 위에서 호출한다. 권한이 없으면 페이지 실행을 멈춘다. (콜백 안에서는 allowed를 쓸 것)

        force=True면 즉시 Firebase에 다시 확인한다. 계정 생성, 역할 변경 같은
        중요한 작업 직전에는 force=True로 다시 호출할 것.
        """
        if Session.allowed(*roles, force=force):
            return
        if st.session_state.session is None:  # 세션이 무효 → 로그인 화면으로
            st.rerun()
        st.error("접근 권한이 없습니다.")
        st.stop()

    @staticmethod
    def require_admin(force=False):
        Session.require_role("admin", force=force)

    @property
    def get_role(self):
        return self.profile.get("role")


    # ------------------------------------------------------------ 검증

    def validate(self, touch=True, force=False):
        """세션이 아직 유효하면 True. 필요하면 토큰 갱신과 재검증을 하며 이 객체를 갱신한다.

        touch: 사용자 조작으로 실행된 경우 True. 자동 확인(fragment)에서는 False로 호출해
               자동 로그아웃 시간이 늘어나지 않게 한다.
        force: True면 재검증 간격과 상관없이 즉시 Firebase에 확인한다. (관리자 작업 직전 등)
        """
        now = time.time()
        # Time out시 무효
        if now - self.last_activity > IDLE_TIMEOUT:
            return False
        # 동작을 통한 호출이면 활동 시간을 현재로 갱신
        if touch:
            self.last_activity = now
        # 중요 작업에서의 즉시 확인 / 권한 갱신 및 계정 사항 변경의 5분내 반영 / 만료 직전 토큰 갱신
        if (not force) and (now - self.last_verified < VERIFY_INTERVAL) and (now <= self.expires_at - REFRESH_MARGIN):
            return True
        else:
            try:
                self._verify_with_firebase()
            except _InvalidSession:
                return False
            except _TransientError: # 통신 문제로 확인하지 못함. 토큰이 아직 살아 있으면 유지하고 다음에 다시 확인한다.
                if force or now >= self.expires_at:
                    return False
                logger.warning("session revalidation skipped: transient error")
            return True

    def _refresh_tokens(self):
        """refresh_token으로 id_token을 새로 받는다."""
        try:
            res = requests.post(
                REFRESH_URL,
                params={"key": st.secrets["firebase"]["api_key"]},
                data={"grant_type": "refresh_token", "refresh_token": self.refresh_token},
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
        self.id_token = data["id_token"]
        self.refresh_token = data["refresh_token"]
        self.expires_at = time.time() + int(data["expires_in"])

    def _verify_with_firebase(self):
        """토큰을 갱신(필요 시)하고, 계정 상태와 역할을 Firebase에서 다시 확인한다."""
        init_firebase()

        if time.time() > self.expires_at - REFRESH_MARGIN:
            self._refresh_tokens()

        try:
            # 서명, 만료, 프로젝트 확인 + 강제 로그아웃, 비활성화, 삭제 여부 확인
            claims = auth.verify_id_token(self.id_token, check_revoked=True)
        except (auth.InvalidIdTokenError, auth.UserDisabledError, auth.UserNotFoundError):
            raise _InvalidSession()
        except (auth.CertificateFetchError, firebase_exceptions.FirebaseError):
            raise _TransientError()

        if claims["uid"] != self.uid:
            raise _InvalidSession()

        try:
            profile = get_user(self.uid)
        except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
            raise _TransientError()
        if profile is None:
            raise _InvalidSession()

        self.email = claims.get("email", self.email)
        self.profile = profile
        self.last_verified = time.time()