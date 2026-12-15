"""방사선사 페이지: DICOM 영상 등록(업로드)과 최근 등록 현황."""

import logging

import streamlit as st

from service_modules.dicom_store import (
    STATUS_DUPLICATE,
    STATUS_ERROR,
    STATUS_SAVED,
    DicomStoreError,
    list_recent_studies,
    store_dicom_files,
)
from service_modules.reading import STATUS_NAMES, status_of
from service_modules.session import Session

logger = logging.getLogger(__name__)

ROLE = "radiographer"
RECENT_LIMIT = 50

Session.require_role(ROLE)
st.title("방사선사페이지", anchor=False)
st.button("logout", on_click= Session.sign_out)

# ================================================================ 기능

def do_upload_dicom(files, on_progress=None):
    """files: st.file_uploader(accept_multiple_files=True)의 반환값.
    on_progress: (완료 개수, 전체 개수) 콜백.
    반환: {"ok", "message", "rows"} — rows는 파일별 결과 행 목록.
    """
    if not files:
        return {"ok": False, "message": "업로드할 파일이 없습니다.", "rows": []}
    Session.require_role(ROLE, force=True)  # 저장 직전에 권한을 Firebase에 즉시 다시 확인
    actor = Session.actor()
    try:
        results = store_dicom_files(files, actor, on_progress=on_progress)
    except DicomStoreError as e:
        return {"ok": False, "message": e.message, "rows": []}

    saved = sum(r["status"] == STATUS_SAVED for r in results)
    duplicate = sum(r["status"] == STATUS_DUPLICATE for r in results)
    failed = sum(r["status"] == STATUS_ERROR for r in results)
    rows = [
        {
            "파일": r["file"],
            "결과": r["status"],
            "사유": r["message"],
            "Study UID": r["study_uid"],
            "Series UID": r["series_uid"],
            "SOP UID": r["sop_uid"],
        }
        for r in results
    ]
    return {
        "ok": failed == 0,
        "message": f"{len(results)}개 중 저장 {saved}, 중복 {duplicate}, 실패 {failed}",
        "rows": rows,
    }


def get_recent_studies(limit=RECENT_LIMIT):
    """최근 등록·갱신된 검사 목록 행. 불러오기에 실패하면 None."""
    try:
        studies = list_recent_studies(limit)
    except Exception:
        logger.exception("radiographer page: failed to load studies")
        return None
    return [
        {
            "환자 ID": s.get("patient_id", ""),
            "환자명": s.get("patient_name", ""),
            "검사일": s.get("study_date", ""),
            "모달리티": ", ".join(s.get("modalities", [])),
            "설명": s.get("description", ""),
            "시리즈 수": s.get("num_series", 0),
            "영상 수": s.get("num_instances", 0),
            "최근 업로드": s["updated_at"].astimezone() if s.get("updated_at") else None,
            "판독 상태": STATUS_NAMES[status_of(s)],
        }
        for s in studies
    ]


# ================================================================ 화면
# 왼쪽: 파일 선택·업로드 / 오른쪽: 업로드 결과와 최근 등록 검사

st.session_state.setdefault("rg_result", None)
st.session_state.setdefault("rg_nonce", 0)  # 업로드 성공 후 파일 선택을 비우기 위한 키 접미사

left, right = st.columns([2, 4], gap="medium")

with left:
    files = st.file_uploader("DICOM 파일", accept_multiple_files=True,
                             key=f"rg_files_{st.session_state.rg_nonce}")
    if st.button("업로드", type="primary", width="stretch", disabled=not files):
        progress = st.progress(0.0, text="업로드 중...")
        result = do_upload_dicom(
            files,
            on_progress=lambda done, total: progress.progress(done / total, text=f"{done}/{total}"),
        )
        st.session_state.rg_result = result
        if result["ok"]:
            st.session_state.rg_nonce += 1
        st.rerun()

with right:
    result = st.session_state.rg_result
    if result:
        if result["ok"]:
            st.success(result["message"])
        elif result["rows"]:
            st.warning(result["message"])  # 일부만 실패
        else:
            st.error(result["message"])
        if result["rows"]:
            st.dataframe(result["rows"], hide_index=True, width="stretch")
        st.divider()

    st.subheader("최근 등록 검사", anchor=False)
    rows = get_recent_studies()
    if rows is None:
        st.error("데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
    else:
        st.caption(f"{len(rows)}건")
        st.dataframe(rows, hide_index=True, width="stretch")
