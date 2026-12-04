"""DICOM 업로드: 파일은 서버 로컬 디스크에, 메타데이터는 Firestore에 저장한다.

디스크  : {dicom_root}/{StudyInstanceUID}/{SeriesInstanceUID}/{SOPInstanceUID}.dcm
Firestore:
    patients/{patient_key}        patient_key = sha256(PatientID) 앞 32자
    studies/{StudyInstanceUID}
    series/{SeriesInstanceUID}
    instances/{SOPInstanceUID}    storage_path는 dicom_root 기준 상대경로

dicom_root는 .streamlit/secrets.toml 의 [storage] dicom_root 에서 읽는다.
상대경로면 프로젝트 루트 기준으로 해석한다.
"""

import hashlib
import io
import os
import re
from pathlib import Path

import pydicom
import streamlit as st
from firebase_admin import firestore
from google.api_core import exceptions as google_exceptions
from pydicom.errors import InvalidDicomError

from service_modules.audit import log_admin_action
from service_modules.db import get_db

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UID_RE = re.compile(r"^[0-9]+(\.[0-9]+)*$")
MAX_UID_LENGTH = 64

STATUS_SAVED = "저장"
STATUS_DUPLICATE = "중복(건너뜀)"
STATUS_ERROR = "실패"


class DicomStoreError(Exception):
    """저장소 설정 문제처럼 업로드 전체를 진행할 수 없는 오류."""

    def __init__(self, message):
        self.message = message
        super().__init__(message)


def dicom_root():
    try:
        root = Path(st.secrets["storage"]["dicom_root"])
    except (KeyError, FileNotFoundError):
        raise DicomStoreError("secrets.toml에 [storage] dicom_root 설정이 필요합니다.")
    return root if root.is_absolute() else PROJECT_ROOT / root


def _text(ds, keyword):
    value = ds.get(keyword)
    return "" if value is None else str(value).strip()


def _int(ds, keyword):
    try:
        return int(ds.get(keyword))
    except (TypeError, ValueError):
        return None


def _valid_uid(uid):
    return bool(uid) and len(uid) <= MAX_UID_LENGTH and UID_RE.match(uid) is not None


def _result(filename, status, message="", study_uid="", series_uid="", sop_uid=""):
    return {
        "file": filename,
        "status": status,
        "message": message,
        "study_uid": study_uid,
        "series_uid": series_uid,
        "sop_uid": sop_uid,
    }


def store_dicom(data, filename, actor):
    """DICOM 파일 하나를 저장하고 결과(dict)를 반환한다. 파일 단위 오류는 예외 대신 결과로 돌려준다."""
    root = dicom_root()

    try:
        ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
    except (InvalidDicomError, EOFError, ValueError, TypeError):
        return _result(filename, STATUS_ERROR, "DICOM 파일이 아니거나 손상된 파일입니다.")

    study_uid = _text(ds, "StudyInstanceUID")
    series_uid = _text(ds, "SeriesInstanceUID")
    sop_uid = _text(ds, "SOPInstanceUID")
    if not all(_valid_uid(u) for u in (study_uid, series_uid, sop_uid)):
        return _result(filename, STATUS_ERROR, "Study/Series/SOP UID가 없거나 형식이 잘못되었습니다.")

    db = get_db()
    patient_id = _text(ds, "PatientID")
    patient_key = hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:32]
    modality = _text(ds, "Modality")

    patient_ref = db.collection("patients").document(patient_key)
    study_ref = db.collection("studies").document(study_uid)
    series_ref = db.collection("series").document(series_uid)
    instance_ref = db.collection("instances").document(sop_uid)

    try:
        if instance_ref.get().exists:
            return _result(filename, STATUS_DUPLICATE, "이미 저장된 영상입니다.", study_uid, series_uid, sop_uid)
        study_exists = study_ref.get().exists
        series_exists = series_ref.get().exists
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        return _result(filename, STATUS_ERROR, "데이터베이스에 연결하지 못했습니다.", study_uid, series_uid, sop_uid)

    # 1) 파일 먼저 저장 (임시 파일에 쓰고 이름을 바꿔서, 중간에 실패해도 깨진 파일이 남지 않게 한다)
    rel_path = Path(study_uid) / series_uid / f"{sop_uid}.dcm"
    abs_path = root / rel_path
    tmp_path = abs_path.with_suffix(".dcm.tmp")
    try:
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(data)
        os.replace(tmp_path, abs_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        return _result(filename, STATUS_ERROR, "서버 디스크에 파일을 저장하지 못했습니다.", study_uid, series_uid, sop_uid)

    # 2) 메타데이터를 한 번에 저장
    now = firestore.SERVER_TIMESTAMP
    batch = db.batch()
    batch.set(patient_ref, {
        "patient_id": patient_id,
        "name": _text(ds, "PatientName"),
        "birth_date": _text(ds, "PatientBirthDate"),
        "sex": _text(ds, "PatientSex"),
        "updated_at": now,
    }, merge=True)

    study_data = {
        "patient_key": patient_key,
        "patient_id": patient_id,
        "patient_name": _text(ds, "PatientName"),
        "study_date": _text(ds, "StudyDate"),
        "accession_number": _text(ds, "AccessionNumber"),
        "description": _text(ds, "StudyDescription"),
        "num_instances": firestore.Increment(1),
        "updated_at": now,
    }
    if modality:
        study_data["modalities"] = firestore.ArrayUnion([modality])
    if not series_exists:
        study_data["num_series"] = firestore.Increment(1)
    if not study_exists:
        study_data["created_at"] = now
    batch.set(study_ref, study_data, merge=True)

    series_data = {
        "study_uid": study_uid,
        "modality": modality,
        "series_number": _int(ds, "SeriesNumber"),
        "description": _text(ds, "SeriesDescription"),
        "num_instances": firestore.Increment(1),
        "updated_at": now,
    }
    if not series_exists:
        series_data["created_at"] = now
    batch.set(series_ref, series_data, merge=True)

    batch.set(instance_ref, {
        "study_uid": study_uid,
        "series_uid": series_uid,
        "patient_key": patient_key,
        "instance_number": _int(ds, "InstanceNumber"),
        "rows": _int(ds, "Rows"),
        "columns": _int(ds, "Columns"),
        "storage_path": rel_path.as_posix(),
        "original_filename": filename,
        "uploaded_by": actor["uid"],
        "uploaded_at": now,
    })

    try:
        batch.commit()
    except (google_exceptions.GoogleAPICallError, google_exceptions.RetryError):
        abs_path.unlink(missing_ok=True)  # DB에 없는 파일이 남지 않게 되돌린다.
        return _result(filename, STATUS_ERROR, "메타데이터를 저장하지 못했습니다.", study_uid, series_uid, sop_uid)

    return _result(filename, STATUS_SAVED, "", study_uid, series_uid, sop_uid)


def store_dicom_files(files, actor, on_progress=None):
    """여러 파일을 저장하고 파일별 결과 목록을 반환한다. 업로드 한 번을 관리자 로그 한 건으로 남긴다.

    files: name 속성과 getvalue() 메서드가 있는 객체 목록 (Streamlit UploadedFile)
    on_progress: (완료 개수, 전체 개수)를 받는 콜백 (진행 표시용)
    """
    dicom_root()  # 설정이 없으면 파일을 처리하기 전에 DicomStoreError
    results = []
    for i, file in enumerate(files, start=1):
        results.append(store_dicom(file.getvalue(), file.name, actor))
        if on_progress:
            on_progress(i, len(files))

    counts = {
        "saved": sum(r["status"] == STATUS_SAVED for r in results),
        "duplicate": sum(r["status"] == STATUS_DUPLICATE for r in results),
        "failed": sum(r["status"] == STATUS_ERROR for r in results),
    }
    log_admin_action(actor, "dicom_upload", detail=counts)
    return results


def list_recent_studies(limit=50):
    query = (
        get_db().collection("studies")
        .order_by("updated_at", direction=firestore.Query.DESCENDING)
        .limit(limit)
    )
    return [{"study_uid": doc.id, **(doc.to_dict() or {})} for doc in query.stream()]
