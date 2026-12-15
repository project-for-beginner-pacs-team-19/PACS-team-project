
import pydicom

from google.cloud.firestore_v1.base_query import FieldFilter

from service_modules.db import get_db
from service_modules.dicom_store import dicom_root
from service_modules.authentication import require_role


# 환자 목록 조회
def list_patients():
    require_role("doctor", "user")

    docs = get_db().collection("patients").stream()

    return [
        {**(doc.to_dict() or {}), "patient_key": doc.id}
        for doc in docs
    ]


# 특정 환자의 검사 목록 조회
def list_studies(patient_key):
    require_role("doctor", "user")

    docs = (
        get_db()
        .collection("studies")
        .where(filter=FieldFilter(
            "patient_key", "==", patient_key
        ))
        .stream()
    )

    return [
        {**(doc.to_dict() or {}), "study_uid": doc.id}
        for doc in docs
    ]


# 특정 검사의 시리즈 목록 조회
def list_series(study_uid):
    require_role("doctor", "user")

    docs = (
        get_db()
        .collection("series")
        .where(filter=FieldFilter(
            "study_uid", "==", study_uid
        ))
        .stream()
    )

    rows = [
        {**(doc.to_dict() or {}), "series_uid": doc.id}
        for doc in docs
    ]

    rows.sort(
        key=lambda x: (
            x.get("series_number") is None,
            x.get("series_number") or 0
        )
    )

    return rows


# 특정 시리즈의 영상 목록 조회
def list_instances(series_uid):
    require_role("doctor", "user")

    docs = (
        get_db()
        .collection("instances")
        .where(filter=FieldFilter(
            "series_uid", "==", series_uid
        ))
        .stream()
    )

    rows = [
        {**(doc.to_dict() or {}), "sop_uid": doc.id}
        for doc in docs
    ]

    rows.sort(
        key=lambda x: (
            x.get("instance_number") is None,
            x.get("instance_number") or 0
        )
    )

    return rows


# 서버에 저장된 DICOM 파일 읽기
def read_dicom(sop_uid):
    require_role("doctor", "user")

    doc = (
        get_db()
        .collection("instances")
        .document(sop_uid)
        .get()
    )

    if not doc.exists:
        raise FileNotFoundError("등록되지 않은 영상입니다.")

    instance = doc.to_dict() or {}

    root = dicom_root().resolve()

    path = (
        root / instance["storage_path"]
    ).resolve()

    # 지정된 저장소 외부의 파일 접근 방지
    if not path.is_relative_to(root):
        raise ValueError("잘못된 영상 저장 경로입니다.")

    if not path.is_file():
        raise FileNotFoundError(
            "저장된 DICOM 파일이 없습니다."
        )

    return pydicom.dcmread(path)
