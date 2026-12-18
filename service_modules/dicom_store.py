"""DICOM 저장·조회: 파일은 서버 로컬 디스크에, 메타데이터는 Firestore에 저장한다.

업로드(store_dicom_files), 뷰어 조회(list_*, load_instance_image), 처리 결과 영상 저장(store_derived_image).

디스크  : {dicom_root}/{StudyInstanceUID}/{SeriesInstanceUID}/{SOPInstanceUID}.dcm
Firestore (문서 저장은 db.py가 맡는다):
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
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
import streamlit as st
from google.api_core import exceptions as google_exceptions
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from service_modules import db
from service_modules.audit import log_admin_action
from service_modules.reading import INITIAL_STATUS, registration_history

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


def store_dicom(data, filename, actor, series_extra=None, instance_extra=None):
    """DICOM 파일 하나를 저장하고 결과(dict)를 반환한다. 파일 단위 오류는 예외 대신 결과로 돌려준다.

    series_extra / instance_extra: series·instances 문서에 함께 저장할 추가 필드 (AI 결과의 원본 연결 등)
    """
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

    patient_id = _text(ds, "PatientID")
    patient_key = hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:32]
    modality = _text(ds, "Modality")

    try:
        if db.get_instance(sop_uid) is not None:
            return _result(filename, STATUS_DUPLICATE, "이미 저장된 영상입니다.", study_uid, series_uid, sop_uid)
        study_exists = db.get_study(study_uid) is not None
        series_exists = db.get_series(series_uid) is not None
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
    #    새 검사는 판독 대기로 등록하고 상태 이력에 '등록'을 남긴다.
    #    (기존 검사에 영상·AI 결과가 추가될 때는 판독 상태를 건드리지 않는다)
    try:
        db.save_dicom_metadata(
            patient_key=patient_key,
            patient={
                "patient_id": patient_id,
                "name": _text(ds, "PatientName"),
                "birth_date": _text(ds, "PatientBirthDate"),
                "sex": _text(ds, "PatientSex"),
            },
            study_uid=study_uid,
            study={
                "patient_key": patient_key,
                "patient_id": patient_id,
                "patient_name": _text(ds, "PatientName"),
                "study_date": _text(ds, "StudyDate"),
                "accession_number": _text(ds, "AccessionNumber"),
                "description": _text(ds, "StudyDescription"),
            },
            modality=modality,
            series_uid=series_uid,
            series={
                "study_uid": study_uid,
                "modality": modality,
                "series_number": _int(ds, "SeriesNumber"),
                "description": _text(ds, "SeriesDescription"),
                **(series_extra or {}),
            },
            sop_uid=sop_uid,
            instance={
                **(instance_extra or {}),
                "study_uid": study_uid,
                "series_uid": series_uid,
                "patient_key": patient_key,
                "instance_number": _int(ds, "InstanceNumber"),
                "rows": _int(ds, "Rows"),
                "columns": _int(ds, "Columns"),
                "storage_path": rel_path.as_posix(),
                "original_filename": filename,
                "uploaded_by": actor.uid,
            },
            new_study=not study_exists,
            new_series=not series_exists,
            initial_status=INITIAL_STATUS,
            history=registration_history(actor),
        )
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
    return db.list_recent_studies(limit)


# ---------------------------------------------------------------- 조회 (뷰어용)

def _sort_key(number):
    """번호가 없는(None) 항목은 뒤로 보낸다."""
    return (number is None, number or 0)


def list_series(study_uid):
    """검사에 속한 시리즈 목록 (SeriesNumber 순)."""
    return sorted(db.list_series(study_uid), key=lambda s: _sort_key(s.get("series_number")))


def list_instances(series_uid):
    """시리즈에 속한 영상 목록 (InstanceNumber 순)."""
    return sorted(db.list_instances(series_uid), key=lambda i: _sort_key(i.get("instance_number")))


def _to_display_array(ds):
    """DICOM 픽셀을 화면 표시용 uint8 배열로 바꾼다.

    흑백: Modality LUT(Rescale Slope/Intercept) → VOI LUT(Window Center/Width) 적용 후 0~255로 정규화.
          Window 정보가 없으면 픽셀 최솟값~최댓값을 0~255로 늘린다. MONOCHROME1은 반전한다.
    컬러: 그대로 사용한다 (pydicom이 YBR을 RGB로 변환해 준다).
    여러 프레임이면 첫 프레임만 사용한다.
    """
    pixels = ds.pixel_array
    samples = int(ds.get("SamplesPerPixel", 1))
    frames = int(ds.get("NumberOfFrames", 1) or 1)
    if frames > 1:
        pixels = pixels[0]

    if samples == 3:
        return np.clip(pixels, 0, 255).astype(np.uint8)

    values = apply_voi_lut(apply_modality_lut(pixels, ds), ds).astype(np.float64)
    low, high = float(values.min()), float(values.max())
    if high > low:
        values = (values - low) / (high - low) * 255.0
    else:
        values = np.zeros_like(values)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        values = 255.0 - values
    return values.astype(np.uint8)


def _instance_file(sop_uid):
    """instances 문서와 저장소 안의 실제 파일 경로를 돌려준다. 문제가 있으면 DicomStoreError."""
    root = dicom_root().resolve()
    data = db.get_instance(sop_uid)
    if data is None:
        raise DicomStoreError("영상 정보를 찾을 수 없습니다.")

    path = (root / data.get("storage_path", "")).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise DicomStoreError("저장소에서 영상 파일을 찾을 수 없습니다.")
    return data, path


@st.cache_data(max_entries=20, show_spinner=False)
def load_instance_image(sop_uid):
    """저장된 DICOM 영상 하나를 PIL 이미지로 읽는다. 문제가 있으면 DicomStoreError.

    뷰어는 슬라이더를 움직일 때마다 다시 실행되므로, 같은 영상은 캐시해서 다시 디코딩하지 않는다.
    """
    _, path = _instance_file(sop_uid)

    try:
        ds = pydicom.dcmread(path)
    except (InvalidDicomError, OSError, EOFError, ValueError):
        raise DicomStoreError("DICOM 파일을 읽을 수 없습니다.")
    if "PixelData" not in ds:
        raise DicomStoreError("영상 데이터(PixelData)가 없는 DICOM입니다.")

    try:
        array = _to_display_array(ds)
    except (RuntimeError, NotImplementedError, ValueError, AttributeError) as e:
        # 지원하지 않는 압축 형식이거나 픽셀 정보가 맞지 않는 경우
        raise DicomStoreError(f"이 영상의 픽셀 데이터를 해석할 수 없습니다. ({type(e).__name__})")
    return Image.fromarray(array)


@st.cache_data(max_entries=20, show_spinner=False)
def load_window_pixels(sop_uid):
    """흑백 첫 프레임의 Modality LUT 적용 픽셀과 반전 여부."""
    _, path = _instance_file(sop_uid)
    try:
        ds = pydicom.dcmread(path)
        if int(ds.get("SamplesPerPixel", 1)) != 1:
            return None, False
        pixels = ds.pixel_array
        if int(ds.get("NumberOfFrames", 1) or 1) > 1:
            pixels = pixels[0]
        values = apply_modality_lut(pixels, ds).astype(np.float64)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("Invalid grayscale pixels")
        return values, ds.get("PhotometricInterpretation") == "MONOCHROME1"
    except (InvalidDicomError, OSError, EOFError, ValueError, RuntimeError, AttributeError, NotImplementedError, TypeError) as e:
        raise DicomStoreError("Window 설정용 픽셀을 읽을 수 없습니다.") from e


def load_window_image(sop_uid, width, level):
    values, mono1 = load_window_pixels(sop_uid)
    if values is None:
        return load_instance_image(sop_uid)
    if not np.isfinite(width) or not np.isfinite(level) or width < 1:
        raise ValueError("Invalid Window Width/Level")
    if width == 1:
        result = np.where(values > level - 0.5, 255, 0)
    else:
        result = np.clip(((values - (level - 0.5)) / (width - 1) + 0.5) * 255, 0, 255)
    if mono1:
        result = 255 - result
    return Image.fromarray(result.astype(np.uint8))


# ---------------------------------------------------------------- 파생 영상 저장 (처리 결과: 전처리 + AI)

# 원본에서 그대로 복사할 환자·검사 태그 (같은 검사에 묶이도록)
_COPIED_TAGS = (
    "PatientID", "PatientName", "PatientBirthDate", "PatientSex",
    "StudyInstanceUID", "StudyDate", "StudyTime", "StudyID",
    "AccessionNumber", "StudyDescription", "ReferringPhysicianName",
)
DERIVED_SERIES_OFFSET = 1000  # 결과 시리즈 번호 = 1000 + 원본 시리즈 번호 (목록에서 원본 뒤로 정렬)


def _secondary_capture(source, image, series_uid, sop_uid, series_number, description):
    """PIL 이미지를 원본과 같은 검사에 속하는 Secondary Capture DICOM(bytes)으로 감싼다."""
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    pixels = np.asarray(image, dtype=np.uint8)

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    for keyword in _COPIED_TAGS:
        if keyword in source:
            setattr(ds, keyword, source[keyword].value)

    now = datetime.now()
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = series_number
    ds.SeriesDescription = description
    ds.InstanceNumber = source.get("InstanceNumber", 1)
    ds.Modality = "OT"
    ds.ConversionType = "WSD"
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.DerivationDescription = description
    ds.ContentDate = now.strftime("%Y%m%d")
    ds.ContentTime = now.strftime("%H%M%S")

    ref = Dataset()
    ref.ReferencedSOPClassUID = source.SOPClassUID
    ref.ReferencedSOPInstanceUID = source.SOPInstanceUID
    ds.SourceImageSequence = [ref]

    ds.Rows, ds.Columns = pixels.shape[:2]
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    if pixels.ndim == 2:
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
    else:
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = "RGB"
        ds.PlanarConfiguration = 0
    ds.PixelData = pixels.tobytes()

    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


MAX_DESCRIPTION_LENGTH = 64  # SeriesDescription(LO) 최대 길이


def derived_uids(source_series_uid, source_sop_uid, settings_key):
    """처리 결과의 (시리즈 UID, 영상 UID). 같은 원본·설정이면 항상 같다 (저장 전에 이력에 먼저 기록할 수 있게)."""
    return (generate_uid(entropy_srcs=["derived-series", source_series_uid, settings_key]),
            generate_uid(entropy_srcs=["derived-instance", source_sop_uid, settings_key]))


def store_derived_image(source_sop_uid, image, actor, *, settings_key, description, ai_model=None):
    """처리 결과 이미지를 원본과 같은 검사의 새 시리즈로 저장하고 store_dicom 결과(dict)를 반환한다.

    - 시리즈 UID는 (원본 시리즈, settings_key)로, 영상 UID는 (원본 영상, settings_key)로 정해진다.
      → 같은 영상을 같은 설정으로 다시 저장하면 '중복'으로 건너뛰고, 설정이 다르면 다른 시리즈가 된다.
      → settings_key에는 결과 영상을 바꾸는 설정(전처리 파라미터, AI 모델 버전)을 모두 넣을 것.
    - description: 시리즈 설명 (ASCII 권장, 64자에서 자른다)
    - series.derived_from / instances.source_sop_uid 로 원본과 연결해 둔다.
    """
    source_doc, path = _instance_file(source_sop_uid)
    try:
        source = pydicom.dcmread(path, stop_before_pixels=True)
    except (InvalidDicomError, OSError, EOFError, ValueError):
        raise DicomStoreError("원본 DICOM 파일을 읽을 수 없습니다.")

    source_series_uid = source_doc.get("series_uid") or _text(source, "SeriesInstanceUID")
    series_uid, sop_uid = derived_uids(source_series_uid, source_sop_uid, settings_key)
    series_number = DERIVED_SERIES_OFFSET + (_int(source, "SeriesNumber") or 0)
    description = description[:MAX_DESCRIPTION_LENGTH]

    data = _secondary_capture(source, image, series_uid, sop_uid, series_number, description)
    return store_dicom(
        data,
        f"RESULT_{source_sop_uid}.dcm",
        actor,
        series_extra={"derived_from": source_series_uid, "ai_model": ai_model},
        instance_extra={"source_sop_uid": source_sop_uid},
    )
