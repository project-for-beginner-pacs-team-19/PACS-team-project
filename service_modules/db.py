"""Firestore 접근 계층.

컬렉션 구조(문서 경로·필드 이름)와 Firestore 문법(서버 시각, 카운터 증가, 트랜잭션, 배치)은 이 모듈만 안다.
서비스 모듈(session, audit, user_admin, dicom_store, reading, ai_processing)은 여기 함수만 호출하고,
업무 규칙(상태 전이, 권한, 입력 검사)만 맡는다.

문서를 읽는 함수는 dict(문서 id 포함) 또는 None을 돌려준다.
"at", "updated_at" 같은 기록 시각은 이 모듈이 서버 시각으로 채운다.

컬렉션
    users/{uid}                             name, role, created_at, created_by
    admin_logs/*, login_logs/*              감사 로그 (+ at)
    patients/{patient_key}                  patient_id, name, birth_date, sex, updated_at
    studies/{study_uid}                     환자·검사 정보, modalities, num_series, num_instances, created_at, updated_at,
                                            read_status, reader_uid, reader_email, read_started_at, read_completed_at,
                                            status_updated_at
    studies/{study_uid}/status_history/*    action, from_status, to_status, reason, actor_uid, actor_email, at
    studies/{study_uid}/notes/*             text, sop_uid, actor_uid, actor_email, at
    studies/{study_uid}/annotations/*       label, text, series_uid, sop_uid, roi, deleted, actor_uid, actor_email, at,
                                            deleted_by, deleted_at
    series/{series_uid}                     study_uid, modality, series_number, description, num_instances,
                                            created_at, updated_at (+ 처리 결과: derived_from, ai_model)
    instances/{sop_uid}                     study_uid, series_uid, patient_key, instance_number, rows, columns,
                                            storage_path, original_filename, uploaded_by, uploaded_at
                                            (+ AI 결과: source_sop_uid)
    reports/{study_uid}                     study_uid, findings, impression, status, author_uid, author_email,
                                            updated_at, finalized_by, finalized_at, addendum_count
    reports/{study_uid}/revisions/*         kind, findings, impression, text, actor_uid, actor_email, at
    processing_logs/{log_id}                study_uid, series_uid, sop_uid, algorithm, version, params, roi, features,
                                            result_series_uid, result_sop_uid, actor_uid, actor_email, at
"""

import firebase_admin
import streamlit as st
from firebase_admin import credentials, firestore

USERS = "users"
ADMIN_LOGS = "admin_logs"
LOGIN_LOGS = "login_logs"
PATIENTS = "patients"
STUDIES = "studies"
SERIES = "series"
INSTANCES = "instances"
REPORTS = "reports"
PROCESSING_LOGS = "processing_logs"

_NOW = firestore.SERVER_TIMESTAMP


# ================================================================ 연결

@st.cache_resource
def init_firebase():
    """Firebase Admin SDK를 한 번만 초기화한다. Auth와 Firestore가 이 초기화를 같이 쓴다."""
    if not firebase_admin._apps:
        cred = credentials.Certificate(dict(st.secrets["firebase_service_account"]))
        firebase_admin.initialize_app(cred)
    return firebase_admin.get_app()


def get_db():
    """Firestore 클라이언트를 반환한다."""
    init_firebase()
    return firestore.client()


def _run_in_transaction(client, work):
    """work(transaction)를 Firestore 트랜잭션으로 실행한다. (테스트에서는 이 함수를 바꿔 끼운다)"""
    return firestore.transactional(work)(client.transaction())


def run_transaction(work):
    """work(tx)를 한 트랜잭션으로 실행한다. tx를 받는 이 모듈의 함수들은 그 트랜잭션 안에서 읽고 쓴다.
    work 도중 예외가 나면 아무것도 저장되지 않는다."""
    return _run_in_transaction(get_db(), work)


# ================================================================ 사용자

def get_user(uid):
    """users/{uid} 문서. 없으면 None."""
    snap = get_db().collection(USERS).document(uid).get()
    if not snap.exists:
        return None
    return {"uid": snap.id, **(snap.to_dict() or {})}


def list_user_profiles():
    """모든 users 문서. {uid: 문서 dict}"""
    return {doc.id: doc.to_dict() or {} for doc in get_db().collection(USERS).stream()}


def create_user_profile(uid, name, role, created_by):
    get_db().collection(USERS).document(uid).set({
        "name": name, "role": role, "created_at": _NOW, "created_by": created_by,
    })


def delete_user_profile(uid):
    get_db().collection(USERS).document(uid).delete()


# ================================================================ 감사 로그

def add_admin_log(record):
    get_db().collection(ADMIN_LOGS).add({**record, "at": _NOW})


def add_login_log(record):
    get_db().collection(LOGIN_LOGS).add({**record, "at": _NOW})


def list_logs(collection, limit):
    """ADMIN_LOGS 또는 LOGIN_LOGS의 최근 기록부터 limit개."""
    query = (get_db().collection(collection)
             .order_by("at", direction=firestore.Query.DESCENDING)
             .limit(limit))
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


# ================================================================ 환자·검사·시리즈·영상

def get_patient(patient_key):
    snap = get_db().collection(PATIENTS).document(patient_key).get()
    if not snap.exists:
        return None
    return {"patient_key": snap.id, **(snap.to_dict() or {})}


def get_study(study_uid, tx=None):
    """studies/{study_uid} 문서. 없으면 None. tx를 주면 그 트랜잭션 안에서 읽는다."""
    snap = get_db().collection(STUDIES).document(study_uid).get(transaction=tx)
    if not snap.exists:
        return None
    return {"study_uid": snap.id, **(snap.to_dict() or {})}


def get_series(series_uid):
    snap = get_db().collection(SERIES).document(series_uid).get()
    if not snap.exists:
        return None
    return {"series_uid": snap.id, **(snap.to_dict() or {})}


def get_instance(sop_uid):
    snap = get_db().collection(INSTANCES).document(sop_uid).get()
    if not snap.exists:
        return None
    return {"sop_uid": snap.id, **(snap.to_dict() or {})}


def list_recent_studies(limit):
    """최근 갱신된 검사부터 limit개."""
    query = (get_db().collection(STUDIES)
             .order_by("updated_at", direction=firestore.Query.DESCENDING)
             .limit(limit))
    return [{"study_uid": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


def list_series(study_uid):
    query = get_db().collection(SERIES).where("study_uid", "==", study_uid)
    return [{"series_uid": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


def list_instances(series_uid):
    query = get_db().collection(INSTANCES).where("series_uid", "==", series_uid)
    return [{"sop_uid": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


def save_dicom_metadata(*, patient_key, patient, study_uid, study, modality, series_uid, series, sop_uid, instance,
                        new_study, new_series, initial_status=None, history=None):
    """DICOM 영상 하나의 메타데이터를 환자·검사·시리즈·영상 문서에 한 번에(batch) 저장한다.

    patient / study / series / instance: 각 문서에 넣을 일반 필드
    modality: 검사의 modalities 목록에 더한다 (빈 값이면 건너뜀)
    new_study: 새 검사면 created_at과 판독 상태(initial_status)를 넣고, history를 status_history에 남긴다
    new_series: 새 시리즈면 검사의 num_series를 1 올리고 created_at을 넣는다
    검사·시리즈의 num_instances는 1씩 오르고, updated_at·uploaded_at은 서버 시각으로 채운다.
    """
    db = get_db()
    study_ref = db.collection(STUDIES).document(study_uid)
    batch = db.batch()

    batch.set(db.collection(PATIENTS).document(patient_key), {**patient, "updated_at": _NOW}, merge=True)

    study_data = {**study, "num_instances": firestore.Increment(1), "updated_at": _NOW}
    if modality:
        study_data["modalities"] = firestore.ArrayUnion([modality])
    if new_series:
        study_data["num_series"] = firestore.Increment(1)
    if new_study:
        study_data.update(created_at=_NOW, read_status=initial_status, status_updated_at=_NOW)
        if history is not None:
            batch.set(study_ref.collection("status_history").document(), {**history, "at": _NOW})
    batch.set(study_ref, study_data, merge=True)

    series_data = {**series, "num_instances": firestore.Increment(1), "updated_at": _NOW}
    if new_series:
        series_data["created_at"] = _NOW
    batch.set(db.collection(SERIES).document(series_uid), series_data, merge=True)

    batch.set(db.collection(INSTANCES).document(sop_uid), {**instance, "uploaded_at": _NOW})
    batch.commit()


# ================================================================ 판독 상태 (트랜잭션 안에서 사용)

_UNCHANGED = object()


def set_read_status(tx, study_uid, status, *, reader=_UNCHANGED, started=False, completed=False):
    """검사의 판독 상태를 바꾼다.

    reader: (uid, email)이면 담당자 지정, None이면 담당자 해제, 생략하면 그대로
    started / completed: 판독 시작·완료 시각을 지금으로 기록
    """
    data = {"read_status": status, "status_updated_at": _NOW}
    if reader is not _UNCHANGED:
        data["reader_uid"], data["reader_email"] = reader if reader is not None else (None, None)
    if started:
        data["read_started_at"] = _NOW
    if completed:
        data["read_completed_at"] = _NOW
    tx.update(get_db().collection(STUDIES).document(study_uid), data)


def add_status_history(tx, study_uid, record):
    """record: action, from_status, to_status, reason, actor_uid, actor_email"""
    ref = get_db().collection(STUDIES).document(study_uid).collection("status_history").document()
    tx.set(ref, {**record, "at": _NOW})


def list_status_history(study_uid):
    query = get_db().collection(STUDIES).document(study_uid).collection("status_history")
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


# ================================================================ 판독문

def get_report(study_uid, tx=None):
    snap = get_db().collection(REPORTS).document(study_uid).get(transaction=tx)
    if not snap.exists:
        return None
    return {"study_uid": snap.id, **(snap.to_dict() or {})}


def save_report(tx, study_uid, *, findings, impression, status, author_uid, author_email, finalized=False):
    """판독문 본문 저장. finalized=True면 확정자·확정 시각도 남긴다."""
    data = {
        "study_uid": study_uid, "findings": findings, "impression": impression, "status": status,
        "author_uid": author_uid, "author_email": author_email, "updated_at": _NOW,
    }
    if finalized:
        data.update(finalized_by=author_email, finalized_at=_NOW)
    tx.set(get_db().collection(REPORTS).document(study_uid), data, merge=True)


def increment_addendum_count(tx, study_uid):
    tx.set(get_db().collection(REPORTS).document(study_uid), {"addendum_count": firestore.Increment(1)}, merge=True)


def add_report_revision(tx, study_uid, record):
    """record: kind, findings, impression, text, actor_uid, actor_email"""
    ref = get_db().collection(REPORTS).document(study_uid).collection("revisions").document()
    tx.set(ref, {**record, "at": _NOW})


def list_report_revisions(study_uid):
    query = get_db().collection(REPORTS).document(study_uid).collection("revisions")
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


# ================================================================ 메모·병변 주석

def add_note(tx, study_uid, record):
    """record: text, sop_uid, actor_uid, actor_email"""
    ref = get_db().collection(STUDIES).document(study_uid).collection("notes").document()
    tx.set(ref, {**record, "at": _NOW})


def list_notes(study_uid):
    query = get_db().collection(STUDIES).document(study_uid).collection("notes")
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


def add_annotation(tx, study_uid, record):
    """record: label, text, series_uid, sop_uid, roi, actor_uid, actor_email"""
    ref = get_db().collection(STUDIES).document(study_uid).collection("annotations").document()
    tx.set(ref, {**record, "deleted": False, "at": _NOW})


def get_annotation(study_uid, annotation_id, tx=None):
    ref = get_db().collection(STUDIES).document(study_uid).collection("annotations").document(annotation_id)
    snap = ref.get(transaction=tx)
    if not snap.exists:
        return None
    return {"id": snap.id, **(snap.to_dict() or {})}


def mark_annotation_deleted(tx, study_uid, annotation_id, deleted_by):
    """문서는 남기고 삭제 표시만 한다."""
    ref = get_db().collection(STUDIES).document(study_uid).collection("annotations").document(annotation_id)
    tx.update(ref, {"deleted": True, "deleted_by": deleted_by, "deleted_at": _NOW})


def list_annotations(study_uid):
    query = get_db().collection(STUDIES).document(study_uid).collection("annotations")
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]


# ================================================================ 처리 이력

def processing_log_exists(log_id, tx=None):
    snap = get_db().collection(PROCESSING_LOGS).document(log_id).get(transaction=tx)
    return snap.exists


def add_processing_log(tx, log_id, record):
    tx.set(get_db().collection(PROCESSING_LOGS).document(log_id), {**record, "at": _NOW})


def get_processing_log(log_id):
    snap = get_db().collection(PROCESSING_LOGS).document(log_id).get()
    if not snap.exists:
        return None
    return {"id": snap.id, **(snap.to_dict() or {})}


def delete_processing_log(log_id):
    get_db().collection(PROCESSING_LOGS).document(log_id).delete()


def list_processing_logs(study_uid):
    query = get_db().collection(PROCESSING_LOGS).where("study_uid", "==", study_uid)
    return [{"id": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]
