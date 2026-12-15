"""판독 흐름: 검사 단위의 판독 상태, 판독문, 메모, 처리 이력.

상태 전이 (검사 1건 기준)
    [업로드]            → 판독 대기   (방사선사가 새 검사를 올리면 dicom_store가 기록)
    판독 대기 → 판독 중  : 판독 시작   (판독의 누구나. 시작한 사람이 담당자가 되고 다른 판독의는 잠김)
    판독 중  → 판독 대기 : 판독 포기   (담당 판독의)
    판독 중  → 판독 대기 : 잠금 해제   (관리자, 사유 필수)
    판독 중  → 판독 완료 : 판독 완료   (담당 판독의, 결론 필수. 판독문 확정)
    판독 완료 → 판독 완료 : 추가 판독  (판독의 누구나. 확정된 판독문은 고치지 않고 덧붙인다)

상태별 허용 동작은 allowed_actions()가 정하고, 모든 변경 함수는 Firestore 트랜잭션 안에서
현재 상태를 다시 읽어 검사한다 (화면에 버튼이 보였더라도 그 사이 상태가 바뀌었으면 거절).

저장 (문서 구조는 db.py)
    studies의 판독 필드와 status_history / notes / annotations, reports와 revisions, processing_logs
    병변 주석은 삭제해도 문서는 남기고 deleted 표시만 한다.
    처리 이력 id = 같은 영상·알고리즘·설정·실행자의 해시 → 같은 결과는 한 번만 저장
"""

import hashlib
import json
import logging

from google.api_core import exceptions as google_exceptions

from service_modules import db
from service_modules.session import Session

logger = logging.getLogger(__name__)

WAITING = "waiting"
READING = "reading"
COMPLETED = "completed"
STATUS_NAMES = {WAITING: "판독 대기", READING: "판독 중", COMPLETED: "판독 완료"}

READER_ROLE = "doctor"
ADMIN_ROLE = "admin"

ACTION_NAMES = {
    "register": "등록",
    "claim": "판독 시작",
    "release": "판독 포기",
    "force_release": "잠금 해제",
    "complete": "판독 완료",
    "addendum": "추가 판독",
}
REVISION_NAMES = {"draft": "임시 저장", "final": "판독 확정", "addendum": "추가 판독"}
LESION_LABELS = ("결절", "종괴", "경화", "무기폐", "기흉", "흉수", "심비대", "기타")

class ReadingError(Exception):
    """판독 작업 실패. message는 화면에 그대로 보여줄 문구."""

    def __init__(self, message):
        self.message = message
        super().__init__(message)


# ---------------------------------------------------------------- 상태·권한 규칙

def status_of(study):
    """판독 상태. 이 기능이 생기기 전에 올라온 검사(필드 없음)는 판독 대기로 본다."""
    return (study or {}).get("read_status") or WAITING


def allowed_actions(study, actor):
    """현재 상태와 사용자 역할로 할 수 있는 동작 집합.

    claim / release / save_report / complete / note / annotate / process / addendum / force_release
    """
    status = status_of(study)
    mine = (study or {}).get("reader_uid") == actor.uid
    actions = set()
    if actor.get_role == READER_ROLE:
        if status == WAITING:
            actions.add("claim")
        elif status == READING and mine:
            actions |= {"release", "save_report", "complete", "note", "annotate", "process"}
        elif status == COMPLETED:
            actions.add("addendum")
    if actor.get_role == ADMIN_ROLE and status == READING:
        actions.add("force_release")
    return actions


def _denied_message(action, study, actor):
    status = status_of(study)
    if action == "force_release":
        return "관리자만 잠금을 해제할 수 있습니다." if actor.get_role != ADMIN_ROLE else "판독 중인 검사만 잠금 해제할 수 있습니다."
    if actor.get_role != READER_ROLE:
        return "판독의만 할 수 있는 작업입니다."
    if status == READING and study.get("reader_uid") != actor.uid:
        return f"{study.get('reader_email') or '다른 판독의'}님이 판독 중인 검사입니다."
    if status == COMPLETED:
        return "판독이 완료된 검사입니다. 추가 판독만 할 수 있습니다."
    if status == WAITING and action != "claim":
        return "판독을 시작한 뒤에 할 수 있습니다."
    return "지금 상태에서는 할 수 없는 작업입니다."


def _require(action, study, actor):
    if action not in allowed_actions(study, actor):
        raise ReadingError(_denied_message(action, study, actor))


def _actor_fields(actor):
    return {"actor_uid": actor.uid, "actor_email": actor.email}


# ---------------------------------------------------------------- 트랜잭션

def _transaction(work):
    """work(tx)를 한 트랜잭션으로 실행. 규칙 위반은 ReadingError 그대로, DB 오류는 안내 문구로 바꾼다."""
    try:
        return db.run_transaction(work)
    except ReadingError:
        raise
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError, ValueError):
        raise ReadingError("데이터베이스에 저장하지 못했습니다. 잠시 후 다시 시도해주세요.")


def _load_study(tx, study_uid):
    study = db.get_study(study_uid, tx)
    if study is None:
        raise ReadingError("검사를 찾을 수 없습니다.")
    return study


def _add_history(tx, study_uid, action, from_status, to_status, actor, reason=""):
    db.add_status_history(tx, study_uid, {
        "action": action, "from_status": from_status, "to_status": to_status, "reason": reason,
        **_actor_fields(actor),
    })


def _change_status(tx, study, action, to_status, actor, reason="", **fields):
    """fields: db.set_read_status의 reader / started / completed"""
    db.set_read_status(tx, study["study_uid"], to_status, **fields)
    _add_history(tx, study["study_uid"], action, status_of(study), to_status, actor, reason)


# 업로드로 새 검사가 생길 때 (dicom_store가 사용)
INITIAL_STATUS = WAITING


def registration_history(actor):
    """새 검사 등록 시 status_history에 남길 기록."""
    return {"action": "register", "from_status": None, "to_status": INITIAL_STATUS, "reason": "",
            **_actor_fields(actor)}


# ---------------------------------------------------------------- 상태 변경

def claim(study_uid, actor):
    """판독 시작: 판독 대기 → 판독 중. 시작한 판독의가 담당자가 된다."""
    def work(tx):
        study = _load_study(tx, study_uid)
        _require("claim", study, actor)
        _change_status(tx, study, "claim", READING, actor, reader=(actor.uid, actor.email), started=True)
    _transaction(work)


def release(study_uid, actor):
    """판독 포기: 판독 중 → 판독 대기 (담당 판독의). 임시 저장한 판독문은 남는다."""
    def work(tx):
        study = _load_study(tx, study_uid)
        _require("release", study, actor)
        _change_status(tx, study, "release", WAITING, actor, reader=None)
    _transaction(work)


def force_release(study_uid, actor, reason):
    """잠금 해제: 판독 중 → 판독 대기 (관리자, 사유 필수)."""
    reason = (reason or "").strip()
    if not reason:
        raise ReadingError("잠금 해제 사유를 입력하세요.")

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("force_release", study, actor)
        _change_status(tx, study, "force_release", WAITING, actor, reason=reason, reader=None)
    _transaction(work)


# ---------------------------------------------------------------- 판독문

def _report_text(findings, impression):
    return (findings or "").strip(), (impression or "").strip()


def _add_revision(tx, study_uid, kind, actor, findings="", impression="", text=""):
    db.add_report_revision(tx, study_uid, {
        "kind": kind, "findings": findings, "impression": impression, "text": text, **_actor_fields(actor),
    })


def save_report(study_uid, actor, findings, impression):
    """판독문 임시 저장 (담당 판독의, 판독 중). 내용이 바뀌지 않았으면 저장하지 않는다."""
    findings, impression = _report_text(findings, impression)

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("save_report", study, actor)
        current = db.get_report(study_uid, tx) or {}
        if current.get("findings", "") == findings and current.get("impression", "") == impression:
            raise ReadingError("변경된 내용이 없습니다.")
        db.save_report(tx, study_uid, findings=findings, impression=impression, status="draft",
                       author_uid=actor.uid, author_email=actor.email)
        _add_revision(tx, study_uid, "draft", actor, findings, impression)
    _transaction(work)


def complete(study_uid, actor, findings, impression):
    """판독 완료: 판독문을 확정하고 판독 중 → 판독 완료 (담당 판독의, 결론 필수)."""
    findings, impression = _report_text(findings, impression)
    if not impression:
        raise ReadingError("결론(Impression)을 입력해야 판독을 완료할 수 있습니다.")

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("complete", study, actor)
        db.save_report(tx, study_uid, findings=findings, impression=impression, status="final",
                       author_uid=actor.uid, author_email=actor.email, finalized=True)
        _add_revision(tx, study_uid, "final", actor, findings, impression)
        _change_status(tx, study, "complete", COMPLETED, actor, completed=True)
    _transaction(work)


def add_addendum(study_uid, actor, text):
    """추가 판독 (판독 완료된 검사, 판독의). 확정된 판독문은 그대로 두고 덧붙인다."""
    text = (text or "").strip()
    if not text:
        raise ReadingError("추가 판독 내용을 입력하세요.")

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("addendum", study, actor)
        db.increment_addendum_count(tx, study_uid)
        _add_revision(tx, study_uid, "addendum", actor, text=text)
        _add_history(tx, study_uid, "addendum", COMPLETED, COMPLETED, actor)
    _transaction(work)


# ---------------------------------------------------------------- 메모

def add_note(study_uid, actor, text, sop_uid=None):
    """검토 메모 (담당 판독의, 판독 중). sop_uid로 어떤 영상에 대한 메모인지 연결할 수 있다."""
    text = (text or "").strip()
    if not text:
        raise ReadingError("메모 내용을 입력하세요.")

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("note", study, actor)
        db.add_note(tx, study_uid, {"text": text, "sop_uid": sop_uid, **_actor_fields(actor)})
    _transaction(work)


# ---------------------------------------------------------------- 병변 주석

def _valid_roi(roi):
    try:
        x1, y1, x2, y2 = (int(v) for v in roi)
    except (TypeError, ValueError):
        return None
    if min(x1, y1) < 0 or x1 >= x2 or y1 >= y2:
        return None
    return [x1, y1, x2, y2]


def add_annotation(study_uid, actor, *, series_uid, sop_uid, roi, label, text=""):
    """병변 주석: 영상의 ROI 영역에 병변 종류와 소견을 단다 (담당 판독의, 판독 중)."""
    if label not in LESION_LABELS:
        raise ReadingError("병변 종류를 선택하세요.")
    roi = _valid_roi(roi)
    if roi is None:
        raise ReadingError("주석을 달 영역(ROI)이 올바르지 않습니다.")
    if not sop_uid or not series_uid:
        raise ReadingError("주석을 달 영상을 선택하세요.")
    text = (text or "").strip()

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("annotate", study, actor)
        db.add_annotation(tx, study_uid, {
            "label": label, "text": text, "series_uid": series_uid, "sop_uid": sop_uid, "roi": roi,
            **_actor_fields(actor),
        })
    _transaction(work)


def delete_annotation(study_uid, actor, annotation_id):
    """주석 삭제 (작성한 판독의, 판독 중). 기록은 남기고 deleted로 표시한다."""
    def work(tx):
        study = _load_study(tx, study_uid)
        _require("annotate", study, actor)
        ann = db.get_annotation(study_uid, annotation_id, tx)
        if not ann or ann.get("deleted"):
            raise ReadingError("이미 삭제되었거나 없는 주석입니다.")
        if ann.get("actor_uid") != actor.uid:
            raise ReadingError("본인이 작성한 주석만 삭제할 수 있습니다.")
        db.mark_annotation_deleted(tx, study_uid, annotation_id, deleted_by=actor.email)
    _transaction(work)


# ---------------------------------------------------------------- 처리 이력

def _processing_id(study_uid, actor_uid, record):
    key = json.dumps([study_uid, actor_uid, record["sop_uid"], record["algorithm"], record["version"],
                      record.get("params") or {}, record.get("roi")], sort_keys=True)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def record_processing(study_uid, actor, *, series_uid, sop_uid, algorithm, version, params=None,
                      roi=None, features=None, result_series_uid=None, result_sop_uid=None):
    """처리 이력 저장 (담당 판독의, 판독 중).

    같은 영상·알고리즘·버전·파라미터·ROI·실행자의 기록은 한 번만 저장한다 (연속 클릭 등 중복 방지).
    roi: (x1, y1, x2, y2) 또는 None, features: {"mean", "std", "variance", ...} 또는 None
    """
    record = {
        "study_uid": study_uid,
        "series_uid": series_uid,
        "sop_uid": sop_uid,
        "algorithm": algorithm,
        "version": version,
        "params": params or {},
        "roi": list(roi) if roi is not None else None,
        "features": features,
        "result_series_uid": result_series_uid,
        "result_sop_uid": result_sop_uid,
    }
    log_id = _processing_id(study_uid, actor.uid, record)

    def work(tx):
        study = _load_study(tx, study_uid)
        _require("process", study, actor)
        if db.processing_log_exists(log_id, tx):
            raise ReadingError("이미 같은 설정으로 저장된 처리 결과입니다.")
        db.add_processing_log(tx, log_id, {**record, **_actor_fields(actor)})
    _transaction(work)


def ensure_can_process(study_uid, actor):
    """영상을 새로 만드는 처리(AI 등) 전에 호출. 담당 판독의가 판독 중인 검사가 아니면 ReadingError."""
    study = get_study(study_uid)
    if study is None:
        raise ReadingError("검사를 찾을 수 없습니다.")
    _require("process", study, actor)


# ---------------------------------------------------------------- 조회

def _sorted_by_time(items):
    return sorted(items, key=lambda d: (d.get("at") is None, d.get("at")))


def get_study(study_uid):
    return db.get_study(study_uid)


def get_report(study_uid):
    return db.get_report(study_uid)


def list_status_history(study_uid):
    return _sorted_by_time(db.list_status_history(study_uid))


def list_notes(study_uid):
    return _sorted_by_time(db.list_notes(study_uid))


def list_annotations(study_uid, include_deleted=False):
    items = _sorted_by_time(db.list_annotations(study_uid))
    return items if include_deleted else [a for a in items if not a.get("deleted")]


def list_revisions(study_uid):
    return _sorted_by_time(db.list_report_revisions(study_uid))


def list_processing(study_uid):
    return _sorted_by_time(db.list_processing_logs(study_uid))


# ---------------------------------------------------------------- 관리자 화면용 조회·변경
# 조회 함수: 화면에 바로 넣을 수 있는 행(dict) 목록을 반환. 불러오기에 실패하면 None.
# 변경 함수: 실행 직전에 관리자 권한을 Firebase에 즉시 다시 확인(force=True)하고,
#           {"ok": bool, "message": str} 를 반환한다.

def get_reading_studies(limit=50, statuses=None, query=""):
    """검사별 판독 상태 행. statuses: [WAITING, READING, COMPLETED] 중 고른 상태만 (None이면 전체)."""
    try:
        studies = db.list_recent_studies(limit)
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
        history = list_status_history(study_uid)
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
            "작업": ACTION_NAMES.get(h.get("action"), h.get("action")),
            "상태": STATUS_NAMES.get(h.get("to_status"), h.get("to_status") or ""),
            "실행자": h.get("actor_email") or "",
            "사유": h.get("reason") or "",
        })
    return rows


def do_force_release(study_uid, reason):
    Session.require_admin(force=True)
    actor = Session.actor()
    try:
        force_release(study_uid, actor, reason)
    except ReadingError as e:
        return {"ok": False, "message": e.message}
    return {"ok": True, "message": "판독 잠금을 해제했습니다. 검사가 판독 대기로 돌아갔습니다."}
