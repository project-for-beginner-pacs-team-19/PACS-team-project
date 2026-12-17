import pathlib
import hashlib
import io

import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut
from pydicom.data import get_testdata_file

import streamlit as st
from google.api_core.exceptions import GoogleAPIError
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

from service_modules.ai_processing import SUPPORTED_MODALITIES as AI_MODALITIES
from service_modules.ai_processing import AIError, model_name, run_on_instance
from service_modules.ai_processing import supports as ai_supports
from service_modules import reading
from service_modules.reading import (
    COMPLETED,
    LESION_LABELS,
    READING,
    STATUS_NAMES,
    WAITING,
    ReadingError,
    status_of,
)
from service_modules.dicom_store import (
    STATUS_DUPLICATE,
    STATUS_ERROR,
    DicomStoreError,
    list_instances,
    list_recent_studies,
    list_series,
    load_instance_image,
    load_window_pixels,
    load_window_image,
)
from service_modules.image_processing import (
    EQUALIZE_METHODS,
    adjust_brightness_gamma,
    analyze_roi,
    draw_roi_box,
    equalize_histogram,
    apply_unsharp_mask,
)
from service_modules.session import Session

VIEWER_ROLE = "doctor"  # 판독의
Session.require_role(VIEWER_ROLE)
me = Session.actor()
css_path = pathlib.Path(__file__).resolve().parent.parent / "css" / "viewer.css"
if css_path.exists():
    st.html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")

st.markdown("""
<style>

.block-container {
    max-width: 100%;
    padding-top: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

.pacs-header {
    background-color: #202631;
    border: 1px solid #374151;
    border-radius: 10px;
    padding: 18px 24px;
    margin-bottom: 20px;
}

.pacs-title {
    color: #f1f5f9;
    font-size: 28px;
    font-weight: bold;
}

.pacs-subtitle {
    color: #94a3b8;
    font-size: 13px;
}

</style>

<div class="pacs-header">
    <div class="pacs-title">
        PACS Medical Viewer
    </div>
    <div class="pacs-subtitle">
        교육용 의료 영상 조회 및 처리 시스템
    </div>
</div>
""", unsafe_allow_html=True)
st.caption("교육용 · 실제 임상 진단을 대체하지 않습니다.")
st.button("로그아웃", on_click=Session.sign_out)

# 화면 분할 레이아웃: 이름 → (행, 열). 화면 상태는 최대 4칸을 유지하고, 레이아웃에 따라 앞에서부터  보여 준다.
LAYOUTS = {"1×1": (1, 1), "2×1": (2, 1), "1×2": (1, 2), "2×2": (2, 2)}
DEFAULT_LAYOUT = "1×2"
COMPARE_MODE = "원본·결과 비교"
SPLIT_MODE = "독립 화면 분할"
VIEWPORT_COUNT = max(r * c for r, c in LAYOUTS.values())
WORKLIST_LIMIT = 500        # 워크리스트·검색 대상: 최근 갱신된 검사 N건
DEFAULT_ROI_SIZE = 150
MAX_ZOOM = 8.0              # 확대 배율 상한
ZOOM_OUTPUT = 1024          # 확대 영상의 표시 해상도 (긴 변 px)

# 워크리스트 판독 상태 필터: 이름 → 검사 하나가 맞는지
STATUS_FILTERS = {
    "전체": lambda s: True,
    "판독 대기": lambda s: status_of(s) == WAITING,
    "내 판독 중": lambda s: status_of(s) == READING and s.get("reader_uid") == me.uid,
    "판독 중": lambda s: status_of(s) == READING,
    "판독 완료": lambda s: status_of(s) == COMPLETED,
}
# 명암 보정: 히스토그램 평활화(없음/전역/CLAHE) → 감마 순서로 적용
EQ_NAMES = {"none": "없음", "global": "전역 평활화", "clahe": "CLAHE"}
DEFAULT_CLIP = 0.01
# 처리 이력의 알고리즘 이름 ("gamma"는 평활화를 넣기 전 기록)
INTENSITY_ALGORITHM, INTENSITY_VERSION = "intensity", "2"
AI_ALGORITHM = "ai_segmentation"
ALGORITHM_NAMES = {
    INTENSITY_ALGORITHM: "명암 보정 (평활화·감마·선명화) + ROI 통계",
    "gamma": "감마 보정 + ROI 통계",
    AI_ALGORITHM: "AI 폐·심장 분할 + CTR",
}
ANNOTATION_COLOR = (255, 220, 0)  # 병변 주석 상자 (노랑)


@st.cache_data(ttl=60, show_spinner=False)
def _studies():
    return list_recent_studies(limit=WORKLIST_LIMIT)


@st.cache_data(ttl=60, show_spinner=False)
def _series(study_uid):
    return list_series(study_uid)


@st.cache_data(ttl=60, show_spinner=False)
def _instances(series_uid):
    return list_instances(series_uid)


@st.cache_data(max_entries=32, show_spinner=False)
def _render(sop_uid, gamma, roi, eq="none", clip=DEFAULT_CLIP, brightness=0, contrast=1.0, invert=False, window=None, unsharp=None):
    """화면 하나의 표시 영상과 ROI 통계. 슬라이더를 움직일 때 바뀌지 않은 화면은 다시 계산하지 않는 다.

    처리 순서: Window/Level → 평활화 → 감마 → 밝기/대비/반전 → 언샤프 마스킹 → ROI
    roi: (x1, y1, x2, y2) 또는 None(ROI 없음)
    반환: (표시 영상, 원본 ROI 통계, 보정 ROI 통계)  — roi가 None이면 통계는 None
    잘못된 ROI·설정은 ValueError (image_processing에서 발생)
    """
    original = load_instance_image(sop_uid)
    processed = adjust_brightness_gamma(equalize_histogram(load_window_image(sop_uid, *window) if window else original, eq, clip_limit=clip), gamma=gamma)
    if contrast != 1.0:
        processed = ImageEnhance.Contrast(processed).enhance(contrast)
    if brightness or invert:
        table = [255 - max(0, min(255, i + brightness)) if invert else max(0, min(255, i + brightness)) for i in range(256)]
        processed = processed.point(table * len(processed.getbands()))
    if unsharp is not None:
        radius, amount = unsharp
        processed = apply_unsharp_mask(processed, radius=radius, amount=amount)
    if roi is None:
        return processed, None, None
    shown = draw_roi_box(processed, *roi, color="red", line_width=3)
    return shown, analyze_roi(original, *roi), analyze_roi(processed, *roi)


def _view_size(size, zoom):
    """배율에 따라 화면에 보이는 영역의 크기(px). 배율 1이면 영상 전체."""
    return max(1, round(size / zoom))


def _center_range(size, view):
    """보이는 영역이 영상 밖으로 나가지 않는 중심 좌표 범위 (lo, hi). 확대 시 영상 안에 머물고 1배 이하에서는 이동 가능."""
    if view >= size:
        return 0, size
    return view // 2, size - (view - view // 2)


def _clamp_center(value, size, view):
    lo, hi = _center_range(size, view)
    return (lo + hi) // 2 if value is None else min(max(int(value), lo), hi)


def _draw_marks(image, marks):
    """병변 주석을 노란 상자와 번호로 그린 복사본 (캐시된 영상을 바꾸지 않게)."""
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    line_width = max(2, image.width // 300)
    font = ImageFont.load_default(size=max(12, image.width // 40))
    for number, x1, y1, x2, y2 in marks:
        draw.rectangle([x1, y1, x2, y2], outline=ANNOTATION_COLOR, width=line_width)
        draw.text((x1 + line_width, max(0, y1 - font.size - line_width)), f"#{number}", fill=ANNOTATION_COLOR,
                  font=font, stroke_width=1, stroke_fill=(0, 0, 0))
    return image


@st.cache_data(max_entries=32, show_spinner=False)
def _display(sop_uid, gamma, roi, eq, clip, zoom, center, marks=(), brightness=0, contrast=1.0, invert=False, rotation=0, window=None, unsharp=None):
    """_render 결과에 병변 주석 상자를 그리고, 배율·중심에 맞춰 잘라 확대한 표시 영상.
    통계는 확대·주석과 무관 (원본 좌표 기준 ROI).

    center: (cx, cy) 원본 영상 좌표, None이면 영상 가운데
    marks : 병변 주석 ((번호, x1, y1, x2, y2), ...)
    """
    shown, orig_stats, proc_stats = _render(sop_uid, gamma, roi, eq, clip, brightness, contrast, invert, window, unsharp)
    if marks:
        shown = _draw_marks(shown, marks)
    width, height = shown.size
    view_w, view_h = _view_size(width, zoom), _view_size(height, zoom)
    cx, cy = center or (None, None)
    if zoom == 1.0 and (cx, cy) in ((None, None), (width // 2, height // 2)):
        return shown.rotate(rotation, expand=True), orig_stats, proc_stats
    left = _clamp_center(cx, width, view_w) - view_w // 2
    top = _clamp_center(cy, height, view_h) - view_h // 2
    crop = shown.crop((left, top, left + view_w, top + view_h))
    # 잘라낸 영역이 화면보다 작으면 브라우저가 흐리게 늘리지 않도록 미리 키운다 (긴 변 ZOOM_OUTPUT px)
    scale = ZOOM_OUTPUT / max(view_w, view_h)
    if scale != 1:
        crop = crop.resize((max(1, round(view_w * scale)), max(1, round(view_h * scale))), Image.Resampling.BICUBIC)
    return crop.rotate(rotation, expand=True), orig_stats, proc_stats


def _comparison_canvas(image):
    """동일한 정사각형 표시 영역에 영상 비율을 유지하여 배치한다."""
    img = image.convert("RGB").copy()
    img.thumbnail((ZOOM_OUTPUT, ZOOM_OUTPUT), Image.Resampling.LANCZOS)
    # 작아도 원본 픽셀 비율을 유지하여 화면 크기를 맞춘다.
    scale = ZOOM_OUTPUT / max(img.size)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                     Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (ZOOM_OUTPUT, ZOOM_OUTPUT), (0, 0, 0))
    canvas.paste(img, ((ZOOM_OUTPUT-img.width)//2, (ZOOM_OUTPUT-img.height)//2))
    return canvas


# 판독 상태·판독문·이력 (다른 판독의가 바꿀 수 있어 짧게 캐시, 내가 바꾸면 _clear_reading_caches로  비운다)
@st.cache_data(ttl=10, show_spinner=False)
def _study_state(study_uid):
    return reading.get_study(study_uid)


@st.cache_data(ttl=30, show_spinner=False)
def _report(study_uid):
    return reading.get_report(study_uid)


@st.cache_data(ttl=30, show_spinner=False)
def _status_history(study_uid):
    return reading.list_status_history(study_uid)


@st.cache_data(ttl=30, show_spinner=False)
def _revisions(study_uid):
    return reading.list_revisions(study_uid)


@st.cache_data(ttl=30, show_spinner=False)
def _notes(study_uid):
    return reading.list_notes(study_uid)


@st.cache_data(ttl=30, show_spinner=False)
def _processing(study_uid):
    return reading.list_processing(study_uid)


@st.cache_data(ttl=30, show_spinner=False)
def _annotations(study_uid):
    # 삭제된 주석도 받아 번호를 매긴다 (삭제해도 다른 주석의 번호가 바뀌지 않게)
    return reading.list_annotations(study_uid, include_deleted=True)


def _clear_reading_caches():
    for fn in (_study_state, _report, _status_history, _revisions, _notes, _processing, _annotations, _studies):
        fn.clear()


def _format_time(value):
    return value.astimezone().strftime("%Y-%m-%d %H:%M") if value is not None else ""


def _status_summary(studies):
    """워크리스트의 판독 상태 칸: '대기 1 · 판독 중 1(내 판독) · 완료 2'"""
    counts = {WAITING: 0, READING: 0, COMPLETED: 0}
    mine = 0
    for s in studies:
        counts[status_of(s)] += 1
        mine += status_of(s) == READING and s.get("reader_uid") == me.uid
    parts = []
    if counts[WAITING]:
        parts.append(f"대기 {counts[WAITING]}")
    if counts[READING]:
        parts.append(f"판독 중 {counts[READING]}" + (" (내 판독)" if mine else ""))
    if counts[COMPLETED]:
        parts.append(f"완료 {counts[COMPLETED]}")
    return " · ".join(parts)


def _format_date(value):
    """DICOM 날짜(YYYYMMDD)를 YYYY-MM-DD로. 형식이 다르면 그대로."""
    if value and len(value) == 8 and value.isdigit():
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return value or ""


def _group_by_patient(studies):
    """검사 목록을 환자별로 묶는다. 환자 안의 검사와 환자 목록 모두 최근 검사일 순."""
    patients = {}
    for s in studies:
        key = s.get("patient_key") or s.get("patient_id") or s["study_uid"]
        patient = patients.setdefault(key, {
            "patient_key": key,
            "patient_id": s.get("patient_id") or "",
            "patient_name": s.get("patient_name") or "",
            "studies": [],
        })
        patient["studies"].append(s)
    for patient in patients.values():
        patient["studies"].sort(key=lambda s: s.get("study_date") or "", reverse=True)
    return sorted(patients.values(), key=lambda p: p["studies"][0].get("study_date") or "", reverse=True)


def _worklist_row(p):
    latest = p["studies"][0]
    return {
        "환자 ID": p["patient_id"],
        "환자 이름": p["patient_name"],
        "판독 상태": _status_summary(p["studies"]),
        "검사 수": len(p["studies"]),
        "최근 검사일": _format_date(latest.get("study_date")),
        "모달리티": ",".join(sorted({m for s in p["studies"] for m in (s.get("modalities") or [])})),
        "최근 검사 설명": latest.get("description") or "",
    }


def _patient_matches(p, query, status_filter, modalities, date_from, date_to):
    """환자의 검사 중 하나라도 검색 조건에 맞으면 표시한다."""
    return any(_matches(s, query, status_filter, modalities, date_from, date_to) for s in p["studies"])


def _matches(s, query, status_filter, modalities, date_from, date_to):
    """검사 하나의 검색 조건. 검색어는 환자 ID·이름·접수번호·검사 설명에서 대소문자 없이 찾는다."""
    if not STATUS_FILTERS[status_filter](s):
        return False
    if query:
        fields = (s.get("patient_id"), s.get("patient_name"), s.get("accession_number"), s.get("description"))
        if not any(query in (f or "").lower() for f in fields):
            return False
    if modalities and not set(modalities) & set(s.get("modalities") or []):
        return False
    study_date = s.get("study_date") or ""
    if date_from and not (study_date and study_date >= date_from.strftime("%Y%m%d")):
        return False
    if date_to and not (study_date and study_date <= date_to.strftime("%Y%m%d")):
        return False
    return True


def _patient_summary(p):
    name = " ".join(x for x in (p["patient_id"], p["patient_name"]) if x) or "환자 정보 없음"
    return f"{name} · 검사 {len(p['studies'])}건"


def _study_label(s):
    parts = [_format_date(s.get("study_date")), ",".join(s.get("modalities") or []), s.get("description")]
    return " ".join(p for p in parts if p) or "날짜 없음"


def _pick_label(se):
    """화면 제목·분석 결과에 쓰는 "검사 · 시리즈" 이름. se에는 '_study'(소속 검사)가 붙어 있다."""
    return f"{_study_label(se['_study'])} · {_series_label(se)}"


def _series_label(s):
    number = s.get("series_number")
    parts = [f"#{number}" if number is not None else "#-", s.get("modality"), s.get("description")]
    count = s.get("num_instances")
    label = " ".join(p for p in parts if p)
    return f"{label} ({count}장)" if count is not None else label


def _instance_label(i):
    number = i.get("instance_number")
    return f"#{number}" if number is not None else i["sop_uid"]


def _default_roi(width, height):
    return (0, 0, min(DEFAULT_ROI_SIZE, width), min(DEFAULT_ROI_SIZE, height))


# ---------------------------------------------------------------- 상태
# viewer_patient : 열어 둔 환자({patient_key, patient_id, patient_name, studies}). None이면 워크리스트 화면.
# worklist_nonce : 워크리스트로 돌아올 때 표의 이전 선택을 지우기 위해 표 key를 바꾸는 값.
# viewports      : 분할 화면별 상태 [{study_uid, series_uid, sop_uid, gamma, roi, eq, clip, zoom, center}]
#                  (환자를 열 때 초기화) eq/clip: 히스토그램 평활화 방법과 CLAHE clip limit
#                  zoom: 확대 배율, center: 확대 시 보이는 영역의 중심 (cx, cy) 원본 좌표 (None이면 가운데)
# vp_active      : 선택된(활성) 화면 번호. 왼쪽 영상 선택·오른쪽 조작 패널은 활성 화면에 적용된다.
# ctl_bound      : 오른쪽·왼쪽 조작 위젯이 어느 (환자, 화면)의 값으로 채워져 있는지
# ctl_sop        : 조작 위젯이 마지막으로 본 영상 (영상이 바뀌면 ROI를 초기화하기 위해)
# 환자 정보는 사용자별 세션에서만 유지한다.
if st.session_state.get("viewer_actor_uid") != me.uid:
    for _key in list(st.session_state.keys()):
        if (_key in {"viewer_patient", "viewports", "vp_active", "viewer_mode", "ctl_bound", "ctl_sop",
                     "note_study", "rd_study", "view_notice", "rd_notice", "note_notice", "ann_notice",
                     "worklist_nonce", "window_bound", "ann_text", "compare_slot"}
                or _key.startswith(("rd_", "ctl_", "wl_", "demo_", "test_", "local_", "roi_"))):
            st.session_state.pop(_key, None)
    st.session_state.viewer_actor_uid = me.uid
st.session_state.setdefault("viewer_patient", None)
st.session_state.setdefault("worklist_nonce", 0)
# vp_layout      : 화면 분할 레이아웃(위젯 값), vp_layout_last: 마지막으로 유효했던 레이아웃
st.session_state.setdefault("viewer_mode", COMPARE_MODE)
st.session_state.setdefault("vp_layout_last", DEFAULT_LAYOUT)
st.session_state.setdefault("vp_layout", st.session_state.vp_layout_last)


def _visible_count():
    rows, cols = LAYOUTS[st.session_state.vp_layout_last]
    return rows * cols


def _set_layout(name):
    st.session_state.vp_layout = name
    st.session_state.vp_layout_last = name
    if st.session_state.get("vp_active", 0) >= _visible_count():
        st.session_state.vp_active = 0  # 숨겨진 화면이 활성이면 첫 화면으로


def _on_layout_change():
    # 선택된 항목을 다시 눌러 선택이 풀리면(None) 이전 레이아웃을 유지한다.
    _set_layout(st.session_state.vp_layout or st.session_state.vp_layout_last)


def _empty_viewport():
    return {"study_uid": None, "series_uid": None, "sop_uid": None, "gamma": 1.0, "roi": None,
            "eq": "none", "clip": DEFAULT_CLIP, "zoom": 1.0, "center": None,
            "brightness": 0, "contrast": 1.0, "invert": False, "rotation": 0, "unsharp": None}


def _bind_unsharp(settings):
    st.session_state.sharp_enabled = settings is not None
    st.session_state.sharp_radius, st.session_state.sharp_amount = settings or (2.0, 1.0)


def _open_patient(patient):
    st.session_state.viewer_patient = patient
    st.session_state.viewports = None
    st.session_state.vp_active = 0
    st.session_state.viewer_mode = COMPARE_MODE
    _set_layout(DEFAULT_LAYOUT)
    st.session_state.ctl_bound = None
    for key in ("rd_notice", "note_notice", "ann_notice", "view_notice", "ann_text"):
        st.session_state.pop(key, None)
    st.session_state.note_study = None
    st.session_state.rd_study = None  # 판독 탭의 검사는 아래에서 기본값(내 판독 중 → 대기 → 최근)으로


def _back_to_worklist():
    st.session_state.viewer_patient = None
    st.session_state.viewports = None
    st.session_state.ctl_bound = None
    st.session_state.worklist_nonce += 1


def _activate(index):
    st.session_state.vp_active = index


def _run_ai(study_uid, series_uid, sop_uid):
    """AI 처리 버튼 콜백. 결과는 view_notice에 남기고, 성공하면 결과 영상을 빈 화면(없으면 옆 화면) 에 띄운다.
    판독 중인(내가 잠근) 검사에서만 실행하고, 실행 결과는 처리 이력에 남긴다.

    (콜백은 스크립트보다 먼저 실행되므로 화면 상태를 여기서 바꿀 수 있다)
    """
    if not Session.allowed(VIEWER_ROLE, force=True):  # 데이터를 바꾸는 작업이라 세션을 즉시 재검증
        return  # 세션이 무효면 로그인 화면으로, 역할이 바뀌었으면 맞는 페이지로 다음 실행에서 app.py가 보낸다
    actor = Session.actor()
    try:
        reading.ensure_can_process(study_uid, actor)
    except ReadingError as e:
        _clear_reading_caches()
        st.session_state.view_notice = ("error", e.message)
        return

    try:
        with st.spinner("AI 처리 중..."):
            result = run_on_instance(sop_uid, actor)
    except (AIError, DicomStoreError) as e:
        st.session_state.view_notice = ("error", e.message)
        return
    if result["status"] == STATUS_ERROR:
        st.session_state.view_notice = ("error", f"AI 결과를 저장하지 못했습니다. {result['message']}")
        return

    # 처리 이력: 이미 같은 기록이 있으면(같은 사람이 같은 영상을 다시 처리) 새로 남기지 않는다.
    ctr = result.get("ctr")
    log_warning = ""
    try:
        reading.record_processing(
            study_uid, actor, series_uid=series_uid, sop_uid=sop_uid,
            algorithm=AI_ALGORITHM, version=model_name(),
            features={k: ctr[k] for k in ("ctr", "heart_width", "thorax_width")} if ctr else None,
            result_series_uid=result["series_uid"], result_sop_uid=result["sop_uid"],
        )
    except ReadingError as e:
        if result["status"] != STATUS_DUPLICATE:
            log_warning = f" (처리 이력은 저장하지 못했습니다: {e.message})"

    _clear_reading_caches()
    _series.clear()
    _instances.clear()

    # 결과는 보이는 화면 중 빈 화면에, 없으면 활성 화면 다음 화면에 띄운다.
    # 1×1이라 옆 화면이 없으면 원본과 나란히 보이도록 1×2로 바꾼다.
    viewports = st.session_state.viewports
    active = st.session_state.vp_active
    if st.session_state.get("viewer_mode") == COMPARE_MODE:
        st.session_state.viewer_mode = SPLIT_MODE
        _set_layout("1×2" if active < 2 else "2×2")
    elif _visible_count() == 1:
        _set_layout("1×2")
    visible = _visible_count()
    target = next(
        (i for i in range(visible) if viewports[i]["sop_uid"] is None),
        (active + 1) % visible,
    )
    viewports[target] = {**_empty_viewport(), "study_uid": result["study_uid"],
                        "series_uid": result["series_uid"], "sop_uid": result["sop_uid"]}

    ctr_text = f" · {_ctr_text(ctr)}" if ctr else " · CTR을 잴 수 없습니다 (폐 양쪽 또는 심장 영역이 충분히 잡히지 않음)."
    if result["status"] == STATUS_DUPLICATE:
        st.session_state.view_notice = ("info", f"이미 AI 처리된 영상입니다. 저장된 결과를 화면 {target + 1}에 표시합니다."
                                                + ctr_text)
    else:
        st.session_state.view_notice = ("success", f"AI 처리 결과를 새 시리즈로 저장하고 화면 {target + 1}에 표시합니다."
                                                   + ctr_text + log_warning)


def _ctr_text(ctr):
    return (f"CTR {ctr['ctr']:.2f} (심장 {ctr['heart_width']}px / 흉곽 {ctr['thorax_width']}px, "
            "0.5 초과 시 심비대 의심 기준 · 교육용 참고값)")


def _save_result(study_uid, series_uid, sop_uid, gamma, roi, eq, clip, brightness=0, contrast=1.0, invert=False, rotation=0, window=None, unsharp=None):
    """결과 저장 버튼 콜백: 활성 화면의 명암 보정 설정(평활화·감마)·ROI와 ROI 통계를 처리 이력에 남 긴다."""
    if not Session.allowed(VIEWER_ROLE, force=True):  # 데이터를 바꾸는 작업이라 세션을 즉시 재검증
        return  # 세션이 무효면 로그인 화면으로, 역할이 바뀌었으면 맞는 페이지로 다음 실행에서 app.py가 보낸다
    actor = Session.actor()
    try:
        _, orig_stats, proc_stats = _render(sop_uid, gamma, roi, eq, clip, brightness, contrast, invert, window, unsharp)
    except DicomStoreError as e:
        st.session_state.view_notice = ("error", e.message)
        return
    except ValueError as e:
        st.session_state.view_notice = ("error", f"설정 오류: {e}")
        return

    def stats(s):
        return {k: round(float(s[k]), 4) for k in ("mean", "std", "variance")} if s else {}

    features = {**stats(proc_stats), "original": stats(orig_stats)} if proc_stats is not None else None

    try:
        reading.record_processing(
            study_uid, actor, series_uid=series_uid, sop_uid=sop_uid,
            algorithm=INTENSITY_ALGORITHM, version=INTENSITY_VERSION,
            params={"equalize": eq, "clip_limit": round(clip, 3) if eq == "clahe" else None, "gamma": round(gamma, 2), "brightness": brightness, "contrast": contrast, "invert": invert, "rotation": rotation, "window": list(window) if window else None, "unsharp": list(unsharp) if unsharp is not None else None},
            roi=roi, features=features,
        )
    except ReadingError as e:
        _clear_reading_caches()
        st.session_state.view_notice = ("error", e.message)
        return
    _processing.clear()
    st.session_state.view_notice = ("success", "처리 결과(평활화·감마·선명화·ROI·통계)를 처리 이력에 저장했습니다.")


READING_DONE = {
    "claim": "판독을 시작했습니다. 다른 판독의는 이 검사를 판독할 수 없습니다.",
    "release": "판독을 포기했습니다. 검사가 판독 대기로 돌아갔습니다.",
    "save": "판독문을 임시 저장했습니다.",
    "complete": "판독을 완료했습니다. 판독문이 확정되었습니다.",
    "addendum": "추가 판독을 저장했습니다.",
    "note": "메모를 남겼습니다.",
    "annotate": "병변 주석을 추가했습니다.",
    "delete_annotation": "병변 주석을 삭제했습니다.",
}


def _reading_action(action, study_uid, sop_uid=None, extra=None):
    """판독·주석 탭 버튼 콜백. 입력값은 위젯 키에서 읽고, 결과는 rd_notice에 남긴다.

    extra: annotate → {"series_uid", "roi"}, delete_annotation → 주석 id
    """
    if not Session.allowed(VIEWER_ROLE, force=True):  # 데이터를 바꾸는 작업이라 세션을 즉시 재검증
        return  # 세션이 무효면 로그인 화면으로, 역할이 바뀌었으면 맞는 페이지로 다음 실행에서 app.py가 보낸다
    actor = Session.actor()
    ss = st.session_state
    notice_key = "ann_notice" if action in ("annotate", "delete_annotation") else ("note_notice" if action == "note" else "rd_notice")
    try:
        if action == "claim":
            reading.claim(study_uid, actor)
        elif action == "release":
            reading.release(study_uid, actor)
        elif action == "save":
            reading.save_report(study_uid, actor, ss[f"rd_findings_{study_uid}"], ss[f"rd_impression_{study_uid}"])
        elif action == "complete":
            reading.complete(study_uid, actor, ss[f"rd_findings_{study_uid}"], ss[f"rd_impression_{study_uid}"])
        elif action == "addendum":
            reading.add_addendum(study_uid, actor, ss[f"rd_addendum_{study_uid}"])
        elif action == "note":
            linked = sop_uid if ss.get(f"rd_note_link_{study_uid}") else None
            reading.add_note(study_uid, actor, ss[f"rd_note_text_{study_uid}"], sop_uid=linked)
        elif action == "annotate":
            reading.add_annotation(study_uid, actor, series_uid=extra["series_uid"], sop_uid=sop_uid,
                                   roi=extra["roi"], label=ss["ann_label"], text=ss["ann_text"])
        elif action == "delete_annotation":
            reading.delete_annotation(study_uid, actor, extra)
    except ReadingError as e:
        ss[notice_key] = ("error", e.message)
        _clear_reading_caches()  # 그 사이 다른 사람이 상태를 바꿨을 수 있다
        return

    _clear_reading_caches()
    ss[notice_key] = ("success", READING_DONE[action])
    if action in ("release", "complete"):
        # 판독 입력란은 다음에 판독을 시작할 때 저장된 판독문으로 다시 채운다
        ss.pop(f"rd_findings_{study_uid}", None)
        ss.pop(f"rd_impression_{study_uid}", None)
    elif action == "addendum":
        ss[f"rd_addendum_{study_uid}"] = ""
    elif action == "note":
        ss[f"rd_note_text_{study_uid}"] = ""
    elif action == "annotate":
        ss.ann_text = ""


def _append_findings(study_uid, text):
    """병변 주석 요약을 작성 중인 소견 입력란 끝에 붙인다 (저장은 임시 저장·판독 완료 때)."""
    key = f"rd_findings_{study_uid}"
    current = st.session_state.get(key, "").rstrip()
    st.session_state[key] = f"{current}\n{text}" if current else text


def _goto_annotation(ann):
    """병변 주석을 활성 화면에 띄우고, 주석 영역을 ROI로 잡아 그 영역이 크게 보이도록 확대한다."""
    viewports = st.session_state.viewports
    active = st.session_state.vp_active
    x1, y1, x2, y2 = ann["roi"]
    try:
        width, height = load_instance_image(ann["sop_uid"]).size
    except DicomStoreError as e:
        st.session_state.view_notice = ("error", e.message)
        return
    # 주석 영역이 보이는 화면의 절반쯤 차지하도록 (0.5 단위, 1~MAX_ZOOM)
    fit = min(width / (x2 - x1), height / (y2 - y1)) / 2
    zoom = min(MAX_ZOOM, max(1.0, int(fit * 2) / 2))
    current = viewports[active]
    viewports[active] = {
        **_empty_viewport(),
        "study_uid": ann["study_uid"], "series_uid": ann["series_uid"], "sop_uid": ann["sop_uid"],
        "gamma": current.get("gamma", 1.0), "eq": current.get("eq", "none"), "clip": current.get("clip", DEFAULT_CLIP),
        "roi": (x1, y1, x2, y2), "zoom": zoom, "center": ((x1 + x2) // 2, (y1 + y2) // 2),
        "unsharp": current.get("unsharp"),
    }
    st.session_state.ctl_bound = None
    st.session_state.view_notice = ("info", f"병변 주석 #{ann['number']}을 화면 {active + 1}에 띄웠 습니다.")


def _load_processing(log):
    """처리 이력 한 건을 활성 화면에 다시 띄운다 (AI는 결과 영상, 명암 보정은 원본 영상 + 저장된 설 정·ROI)."""
    viewports = st.session_state.viewports
    active = st.session_state.vp_active
    if log.get("result_sop_uid"):
        vp = {**_empty_viewport(), "study_uid": log["study_uid"],
              "series_uid": log["result_series_uid"], "sop_uid": log["result_sop_uid"]}
    else:
        roi = log.get("roi")
        params = log.get("params") or {}
        vp = {**_empty_viewport(),
              "study_uid": log["study_uid"], "series_uid": log["series_uid"], "sop_uid": log["sop_uid"],
              "gamma": float(params.get("gamma", 1.0)), "roi": tuple(roi) if roi else None,
              "eq": params.get("equalize") or "none", "clip": float(params.get("clip_limit") or DEFAULT_CLIP),
              "brightness": int(params.get("brightness", 0)), "contrast": float(params.get("contrast", 1.0)),
              "invert": bool(params.get("invert", False)), "rotation": int(params.get("rotation", 0)), "window": tuple(params["window"]) if params.get("window") else None,
              "unsharp": tuple(params["unsharp"]) if params.get("unsharp") is not None else None}
    viewports[active] = vp
    st.session_state.ctl_bound = None  # 조작 위젯을 불러온 값으로 다시 채운다
    st.session_state.view_notice = ("info", f"처리 이력을 화면 {active + 1}에 불러왔습니다.")


# 영상 표시 범위 조절
def window_image(image, width, level):

    low = level - width / 2
    high = level + width / 2

    result = np.clip(image, low, high)
    result = (result - low) / width * 255

    return result.astype(np.uint8)


# 확대, 축소 및 이동
def transform_image(image, zoom, pan_x, pan_y):

    img = Image.fromarray(image)

    canvas_size = 512

    scale = min(
        canvas_size / img.width,
        canvas_size / img.height
    ) * zoom

    new_width = max(1, int(img.width * scale))
    new_height = max(1, int(img.height * scale))

    img = img.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    canvas = Image.new(
        "L",
        (canvas_size, canvas_size),
        0
    )

    x = (canvas_size - new_width) // 2 + pan_x
    y = (canvas_size - new_height) // 2 + pan_y

    canvas.paste(img, (x, y))

    return canvas


# 이전 및 다음 영상 이동
def move_image(key, direction, total):

    current = st.session_state.get(key, 0)

    st.session_state[key] = max(
        0,
        min(current + direction, total - 1)
    )


# 영상 선택 및 이동
def select_image(labels, key):

    total = len(labels)

    if total == 0:
        st.info("등록된 영상이 없습니다.")
        st.stop()

    if (
        key not in st.session_state
        or st.session_state[key] >= total
    ):
        st.session_state[key] = 0

    index = st.selectbox(
        "영상 선택",
        list(range(total)),
        format_func=lambda i: labels[i],
        key=key
    )

    return index


# 로컬 DICOM 파일 불러오기
def load_local_dicom():

    uploaded_files = st.file_uploader(
        "DICOM 파일 선택",
        type=["dcm", "dicom"],
        accept_multiple_files=True
    )

    if not uploaded_files:
        st.info("DICOM 파일을 선택해주세요.")
        st.stop()

    labels = [
        file.name
        for file in uploaded_files
    ]

    # 파일 목록이 변경되면 영상 선택 상태도 변경
    group_hash = hashlib.sha256()

    for file in uploaded_files:
        group_hash.update(file.name.encode())
        group_hash.update(
            hashlib.sha256(file.getvalue()).digest()
        )

    key = "local_" + group_hash.hexdigest()

    index = select_image(labels, key)

    uploaded_file = uploaded_files[index]

    data = uploaded_file.getvalue()

    ds = pydicom.dcmread(io.BytesIO(data))

    file_id = (
        "local",
        hashlib.sha256(data).hexdigest()
    )

    return ds, file_id, index, len(labels), key


# 테스트용 PACS 저장소
def load_test_dicom():

    st.caption("가상 환자 데이터입니다. 각 영상 선택에는 동일한 CT 예제 파일을 사용합니다.")

    patients = {
        "P001": {
            "name": "테스트 환자 A",
            "studies": [
                "CT 검사 01",
                "CT 검사 02"
            ]
        },
        "P002": {
            "name": "테스트 환자 B",
            "studies": [
                "CT 검사 03"
            ]
        }
    }

    search = st.text_input(
        "환자 이름 또는 ID 검색",
        key="test_search"
    ).strip().lower()

    filtered = [
        key for key, value in patients.items()
        if search in key.lower()
        or search in value["name"].lower()
    ]

    if not filtered:
        st.warning("검색 결과가 없습니다.")
        st.stop()

    patient = st.selectbox(
        "환자 선택",
        filtered,
        format_func=lambda x:
            f"{x} - {patients[x]['name']}"
    )

    study = st.selectbox(
        "검사 선택",
        patients[patient]["studies"],
        key=f"test_study_{patient}"
    )

    series = st.selectbox(
        "시리즈 선택",
        ["Series 1", "Series 2"],
        key=f"test_series_{patient}_{study}"
    )

    labels = [
        "Image 1",
        "Image 2",
        "Image 3"
    ]

    key = (
        f"test_image_{patient}_{study}_{series}"
    )

    index = select_image(labels, key)

    ds = pydicom.dcmread(
        get_testdata_file("CT_small.dcm")
    )

    file_id = (
        "test",
        patient,
        study,
        series,
        index
    )

    st.success("테스트 영상 로드 완료")

    return ds, file_id, index, len(labels), key


def _educational_dicom_viewer(source):
    # 화면을 3개의 영역으로 분리
    left_panel, center_panel, right_panel = st.columns(
        [1.1, 3.2, 1.1],
        gap="medium"
    )


    # 왼쪽 패널: 환자 및 검사 선택
    with left_panel:

        st.subheader("환자 및 검사")

        st.divider()

        st.caption("비식별 교육용 DICOM 파일만 사용하세요. 저장소에 기록하지 않습니다.")
        st.caption("AI 처리·판독·메모는 실제 PACS 워크리스트에서 사용할 수 있습니다.")

        try:

            if source == "로컬 파일":

                ds, file_id, index, total, image_key = (
                    load_local_dicom()
                )

            else:
                ds, file_id, index, total, image_key = load_test_dicom()

            raw = ds.pixel_array

            if (
                raw.ndim != 2
                or ds.get("SamplesPerPixel", 1) != 1
            ):
                st.error(
                    "단일 프레임 흑백 영상만 지원합니다."
                )
                st.stop()

            image = apply_modality_lut(
                raw, ds
            ).astype(np.float32)

        except FileNotFoundError:

            st.error("DICOM 파일을 찾을 수 없습니다.")
            st.stop()

        except Exception:

            st.error(
                "영상을 불러오지 못했습니다. "
                "파일 형식과 연결 상태를 확인해주세요."
            )
            st.stop()


    # 기본 Window Width / Level 계산
    min_val = float(np.min(image))
    max_val = float(np.max(image))

    default_width = max(max_val - min_val, 1.0)
    default_level = (max_val + min_val) / 2


    # 원본 표시 영상
    original = window_image(
        image,
        default_width,
        default_level
    )

    mono1 = (
        ds.get("PhotometricInterpretation")
        == "MONOCHROME1"
    )

    if mono1:
        original = 255 - original


    # 영상 조작 기본값
    defaults = {
        "demo_zoom": 1.0,
        "demo_pan_x": 0,
        "demo_pan_y": 0,
        "demo_brightness": 0,
        "demo_contrast": 1.0,
        "demo_ww": default_width,
        "demo_wl": default_level,
        "demo_rotation": 0,
        "demo_invert": False,
        "demo_sharp_enabled": False,
        "demo_sharp_radius": 2.0,
        "demo_sharp_amount": 1.0,
    }


    # 새로운 영상 선택 시 초기화
    if (
        st.session_state.get("demo_viewer_file") != file_id
        or any(
            key not in st.session_state
            for key in defaults
        )
    ):

        st.session_state.demo_viewer_file = file_id

        for key, value in defaults.items():
            st.session_state[key] = value


    # 화면 초기화
    def reset_viewer():

        for key, value in defaults.items():
            st.session_state[key] = value


    # 오른쪽 패널: 영상 조작
    with right_panel:

        st.subheader("영상 조작")

        st.divider()

        st.button(
            "화면 초기화",
            on_click=reset_viewer,
            use_container_width=True
        )

        zoom = st.slider(
            "확대 / 축소",
            0.5, 8.0,
            step=0.1,
            key="demo_zoom"
        )

        pan_x = st.slider(
            "좌우 이동",
            -256, 256,
            key="demo_pan_x"
        )

        pan_y = st.slider(
            "상하 이동",
            -256, 256,
            key="demo_pan_y"
        )

        brightness = st.slider(
            "밝기",
            -100, 100,
            key="demo_brightness"
        )

        contrast = st.slider(
            "대비",
            0.5, 3.0,
            step=0.1,
            key="demo_contrast"
        )

        st.divider()

        st.markdown("**Window 설정**")

        ww = st.number_input(
            "Window Width",
            min_value=1.0,
            step=10.0,
            key="demo_ww"
        )

        wl = st.number_input(
            "Window Level",
            step=10.0,
            key="demo_wl"
        )

        st.divider()

        rotation = st.selectbox(
            "회전",
            [0, 90, 180, 270],
            key="demo_rotation"
        )

        invert = st.checkbox(
            "흑백 반전",
            key="demo_invert"
        )
        demo_sharp = st.checkbox("언샤프 마스킹 (선명화)", key="demo_sharp_enabled")
        demo_radius = st.slider("블러 반경 (Radius)", 0.5, 5.0, step=0.5,
                                key="demo_sharp_radius", disabled=not demo_sharp)
        demo_amount = st.slider("선명화 강도 (Amount)", 0.0, 3.0, step=0.1,
                                key="demo_sharp_amount", disabled=not demo_sharp)


    # 영상 처리
    processed = window_image(
        image,
        ww,
        wl
    )

    if mono1:
        processed = 255 - processed

    processed = processed.astype(np.float32)


    # 밝기 및 대비
    processed = (
        (processed - 127.5) * contrast
        + 127.5
        + brightness
    )

    processed = np.clip(
        processed,
        0,
        255
    ).astype(np.uint8)


    # 회전
    processed = np.rot90(
        processed,
        k=rotation // 90
    )


    # 흑백 반전
    if invert:
        processed = 255 - processed
    if demo_sharp:
        processed = np.asarray(apply_unsharp_mask(Image.fromarray(processed),
                                                   radius=demo_radius, amount=demo_amount))


    # 확대, 축소 및 이동
    processed_view = transform_image(
        processed,
        zoom,
        pan_x,
        pan_y
    )


    # 원본 영상 유지
    original_view = transform_image(
        original,
        1.0,
        0,
        0
    )


    # 중앙 패널: 의료 영상 표시
    with center_panel:

        st.subheader("의료 영상 비교")

        st.divider()

        original_col, processed_col = st.columns(2)

        with original_col:

            st.markdown("**원본 영상**")

            st.image(
                original_view,
                use_container_width=True
            )

        with processed_col:

            st.markdown("**조작 결과**")

            st.image(
                processed_view,
                use_container_width=True
            )

        st.divider()

        # 이전 및 다음 영상 이동
        prev_col, count_col, next_col = st.columns(
            [1, 1, 1]
        )

        with prev_col:

            st.button(
                "◀ 이전 영상",
                on_click=move_image,
                args=(image_key, -1, total),
                disabled=(index == 0),
                use_container_width=True
            )

        with count_col:

            st.markdown(
                f"<div style='text-align:center;"
                f"font-size:20px;'>"
                f"{index + 1} / {total}</div>",
                unsafe_allow_html=True
            )

        with next_col:

            st.button(
                "다음 영상 ▶",
                on_click=move_image,
                args=(image_key, 1, total),
                disabled=(index == total - 1),
                use_container_width=True
            )

        st.divider()

        # 영상 정보
        st.subheader("영상 정보")

        info1, info2, info3 = st.columns(3)

        info1.metric(
            "촬영 종류",
            ds.get("Modality", "Unknown")
        )

        info2.metric(
            "영상 너비",
            ds.get("Columns", 0)
        )

        info3.metric(
            "영상 높이",
            ds.get("Rows", 0)
        )

        st.caption(
            "교육용 의료 영상 뷰어 — 실제 진단용이 아닙니다."
        )

# ================================================================ 워크리스트 화면
if st.session_state.viewer_patient is None:
    source = st.radio(
        "영상 불러오기 방식",
        ["PACS 저장소 (실제) · 워크리스트", "로컬 파일", "PACS 저장소 (테스트)"],
        horizontal=True, key="viewer_source",
    )
    if source != "PACS 저장소 (실제) · 워크리스트":
        _educational_dicom_viewer(source)
        st.stop()
    try:
        studies = _studies()
    except GoogleAPIError:
        st.error("검사 목록을 불러오지 못했습니다. 잠시 후 다시 시도해주세요.")
        st.stop()

    if not studies:
        st.info("저장된 검사가 없습니다. 방사선사 페이지에서 DICOM 파일을 업로드하면 여기서 선택할  수 있습니다.")
        st.stop()

    st.subheader("워크리스트")
    f_query, f_status, f_mod, f_from, f_to = st.columns([3, 1, 2, 1, 1], vertical_alignment="bottom")
    with f_query:
        query = st.text_input("검색", key="wl_query", placeholder="환자 ID · 이름 · 접수번호 · 검사 설명")
    with f_status:
        status_filter = st.selectbox("판독 상태", list(STATUS_FILTERS), key="wl_status",
                                     help="환자의 검사 중 하나라도 이 상태이면 표시합니다.")
    with f_mod:
        all_modalities = sorted({m for s in studies for m in (s.get("modalities") or [])})
        modalities = st.multiselect("모달리티", all_modalities, key="wl_modalities")
    with f_from:
        date_from = st.date_input("검사일 시작", value=None, key="wl_date_from")
    with f_to:
        date_to = st.date_input("검사일 끝", value=None, key="wl_date_to")

    patients = _group_by_patient(studies)
    filtered = [p for p in patients if _patient_matches(p, query.strip().lower(), status_filter, modalities, date_from, date_to)]
    st.caption(f"환자 {len(filtered)}명 / 전체 {len(patients)}명 (최근 검사 {len(studies)}건 기준) · "
               "환자를 선택하면 검색 범위에 포함된 해당 환자의 검사가 열립니다.")
    if not filtered:
        st.info("조건에 맞는 환자가 없습니다.")
        st.stop()

    worklist = st.dataframe(
        [_worklist_row(s) for s in filtered],
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"worklist_{st.session_state.worklist_nonce}",
        width="stretch",
    )

    rows = worklist.selection.rows
    if rows and rows[0] < len(filtered):
        _open_patient(filtered[rows[0]])
        st.rerun()
    st.stop()


# ================================================================ 뷰어 화면
patient = st.session_state.viewer_patient
patient_key = patient["patient_key"]

# 기존 3열 UI: 왼쪽 환자/검사 · 중앙 영상 · 오른쪽 영상 조작.
top_bar = st.container()
with top_bar:
    mode_col, split_col, patient_col = st.columns([2, 2, 2])
    with mode_col:
        view_mode = st.radio("보기 방식", [COMPARE_MODE, SPLIT_MODE], key="viewer_mode", horizontal=True)
    with split_col:
        if view_mode == SPLIT_MODE:
            st.segmented_control("화면 분할", list(LAYOUTS), key="vp_layout",
                                 on_change=_on_layout_change, help="행×열")
        else:
            st.caption("선택한 영상의 원본과 조작 결과를 항상 나란히 표시합니다.")
    with patient_col:
        st.caption(_patient_summary(patient))
st.divider()
pick_col, view_col, control_col = st.columns([1.15, 3.2, 1.25], gap="medium")
with pick_col:
    st.button("← 워크리스트", on_click=_back_to_worklist, use_container_width=True)
    st.subheader("환자 및 검사")
    st.caption(_patient_summary(patient))
    st.divider()
with view_col:
    st.subheader("의료 영상 비교" if view_mode == COMPARE_MODE else "분할 영상 뷰어")
    st.divider()
    image_area = st.container()
    nav_area = st.container()
    info_area = st.container()
with control_col:
    st.subheader("영상 조작")
    st.divider()
    actions = st.container()
    col_reset = actions.container()
    col_ai = actions.container()
    col_save = actions.container()
    col_zoom = st.container()
    col_pan_x = st.container()
    col_pan_y = st.container()
    extra_area = st.container()
    col_eq = st.container()
    col_gamma = st.container()
    col_unsharp = st.container()
    roi_area = st.container()

with view_col:
    st.divider()
    tab_read, tab_note, tab_ann, tab_roi, tab_proc = st.tabs(
        ["판독", "환자 메모", "병변 주석", "ROI 분석", "처리 이력"]
    )
analysis_area = tab_roi

# 검사별 최신 판독 상태 (워크리스트에서 가져온 환자 정보는 열 때의 값이라 따로 다시 읽는다)
study_states = {}
for _s in patient["studies"]:
    try:
        study_states[_s["study_uid"]] = _study_state(_s["study_uid"]) or _s
    except GoogleAPIError:
        study_states[_s["study_uid"]] = _s


def _can_process(study_uid):
    return study_uid is not None and "process" in reading.allowed_actions(study_states.get(study_uid), me)


def _can_annotate(study_uid):
    return study_uid is not None and "annotate" in reading.allowed_actions(study_states.get(study_uid), me)


# 환자의 모든 시리즈 (최근 검사 먼저, 검사 안에서는 시리즈 번호 순). 처음 화면 채우기와 화면 제목에 쓴다.
series = [{**se, "_study": s} for s in patient["studies"] for se in _series(s["study_uid"])]
if not series:
    view_col.info("이 환자에게 저장된 시리즈가 없습니다.")
    st.stop()
series_by_uid = {s["series_uid"]: s for s in series}

# 병변 주석 (검사마다 작성 순서대로 #1, #2 ...). 영상별로 모아 화면에 상자로 그린다.
annotations = []
for _uid in study_states:
    try:
        _items = _annotations(_uid)
    except GoogleAPIError:
        _items = []
    annotations += [{**a, "study_uid": _uid, "number": n} for n, a in enumerate(_items, start=1)
                    if not a.get("deleted")]
marks_by_sop = {}
for _a in annotations:
    marks_by_sop.setdefault(_a["sop_uid"], []).append((_a["number"], *_a["roi"]))
st.session_state.setdefault("ann_show", True)

# 처리 이력 (이 환자의 모든 검사, 최신 먼저). AI 결과 영상의 CTR도 여기서 찾는다.
try:
    logs = [log for _uid in study_states for log in _processing(_uid)]
    logs.sort(key=lambda log: (log.get("at") is not None, log.get("at")), reverse=True)
except GoogleAPIError:
    logs = None
ctr_by_result_sop = {}
for _log in logs or []:
    _f = _log.get("features") or {}
    if _log.get("result_sop_uid") and _f.get("ctr") is not None:
        ctr_by_result_sop.setdefault(_log["result_sop_uid"], _f)

# 환자를 처음 열면 시리즈를 순서대로 화면에 하나씩 채운다 (시리즈가 모자라면 나머지 화면은 비움).
if st.session_state.get("viewports") is None:
    viewports = []
    for i in range(VIEWPORT_COUNT):
        vp = _empty_viewport()
        if i < len(series):
            instances = _instances(series[i]["series_uid"])
            if instances:
                vp.update(study_uid=series[i]["_study"]["study_uid"],
                          series_uid=series[i]["series_uid"], sop_uid=instances[0]["sop_uid"])
        viewports.append(vp)
    st.session_state.viewports = viewports
viewports = st.session_state.viewports
visible_count = _visible_count()
if st.session_state.vp_active >= (VIEWPORT_COUNT if view_mode == COMPARE_MODE else visible_count):
    st.session_state.vp_active = 0
active = st.session_state.vp_active
active_vp = viewports[active]

# 활성 화면이 바뀌었으면 조작 위젯을 그 화면의 값으로 채운다 (위젯을 그리기 전이라 값 지정 가능).
if st.session_state.get("ctl_bound") != (patient_key, active):
    st.session_state.ctl_bound = (patient_key, active)
    st.session_state.ctl_study = active_vp["study_uid"]
    st.session_state.ctl_series = active_vp["series_uid"]
    st.session_state.ctl_instance = active_vp["sop_uid"]
    for name, default in (("brightness", 0), ("contrast", 1.0), ("invert", False), ("rotation", 0)):
        st.session_state[f"extra_{name}"] = active_vp.get(name, default)
    st.session_state.pop("window_bound", None)
    st.session_state.gamma_val = active_vp["gamma"]
    st.session_state.eq_method = active_vp.get("eq", "none")
    st.session_state.eq_clip = active_vp.get("clip", DEFAULT_CLIP)
    _bind_unsharp(active_vp.get("unsharp"))
    st.session_state.zoom_val = active_vp.get("zoom", 1.0)
    st.session_state.pan_x, st.session_state.pan_y = active_vp.get("center") or (None, None)
    st.session_state.ctl_sop = active_vp["sop_uid"]
    st.session_state.roi_enabled = active_vp["roi"] is not None
    for k in ("roi_x1", "roi_y1", "roi_x2", "roi_y2"):
        st.session_state.pop(k, None)
    if active_vp["roi"] is not None:
        (st.session_state.roi_x1, st.session_state.roi_y1,
         st.session_state.roi_x2, st.session_state.roi_y2) = active_vp["roi"]

# ---------------------------------------------------------------- 세부 영상 선택 (활성 화면)
with pick_col:
    if view_mode == COMPARE_MODE:
        # 분할 화면에 넣어 둔 다른 영상도 비교할 수 있다.
        def _select_compare():
            st.session_state.vp_active = st.session_state.compare_slot
        st.session_state.compare_slot = active
        st.selectbox("비교 대상 화면", list(range(VIEWPORT_COUNT)),
                     format_func=lambda i: f"화면 {i+1}", key="compare_slot", on_change=_select_compare)
    # 검사 → 시리즈 → 영상 순서로 고른다. 위 상자가 바뀌면 아래 상자의 목록이 바뀌고,
    # 위 상자가 비어 있으면(검사 '선택 안 됨' 등) 아래 상자는 '선택 안 됨'으로 비활성화된다.
    def _disabled_box(label):
        st.selectbox(label, ["선택 안 됨"], disabled=True, key=f"ctl_{label}_off")

    st.caption(f"화면 {active + 1}에 표시할 영상")
    study_by_uid = {s["study_uid"]: s for s in patient["studies"]}
    if st.session_state.get("ctl_study") not in study_by_uid:
        st.session_state.ctl_study = None
    study_uid = st.selectbox(
        "검사",
        [None, *study_by_uid],
        format_func=lambda u: "선택 안 됨" if u is None else _study_label(study_by_uid[u]),
        key="ctl_study",
        help="'선택 안 됨'을 고르면 이 화면을 비웁니다.",
    )

    series_uid = sop_uid = None
    study_series = _series(study_uid) if study_uid is not None else []
    if not study_series:
        _disabled_box("시리즈")
        if study_uid is not None:
            st.info("이 검사에 저장된 시리즈가 없습니다.")
    else:
        study_series_by_uid = {s["series_uid"]: s for s in study_series}
        if st.session_state.get("ctl_series") not in study_series_by_uid:
            st.session_state.ctl_series = study_series[0]["series_uid"]  # 검사가 바뀌면 첫 시리즈
        series_uid = st.selectbox(
            "시리즈", list(study_series_by_uid),
            format_func=lambda u: _series_label(study_series_by_uid[u]),
            key="ctl_series",
        )

    instances = _instances(series_uid) if series_uid is not None else []
    if not instances:
        _disabled_box("영상")
        if series_uid is not None:
            st.info("이 시리즈에 저장된 영상이 없습니다.")
    else:
        instance_by_uid = {i["sop_uid"]: i for i in instances}
        if st.session_state.get("ctl_instance") not in instance_by_uid:
            st.session_state.ctl_instance = instances[0]["sop_uid"]  # 시리즈가 바뀌면 첫 영상
        sop_uid = st.selectbox(
            "영상", list(instance_by_uid), format_func=lambda u: _instance_label(instance_by_uid[u]),
            key="ctl_instance",
        )

        ids = list(instance_by_uid)
        index = ids.index(sop_uid)
        def _navigate(uid):
            st.session_state.ctl_instance = uid
        with nav_area:
            prev, count, nxt = st.columns([1, 1, 1], vertical_alignment="center")
            prev.button("◀ 이전 영상", on_click=_navigate, args=(ids[max(0, index-1)],),
                        disabled=index == 0, use_container_width=True)
            count.markdown(f"**{index+1} / {len(ids)}**")
            nxt.button("다음 영상 ▶", on_click=_navigate, args=(ids[min(len(ids)-1, index+1)],),
                       disabled=index == len(ids)-1, use_container_width=True)

active_error = None
if sop_uid is None:
    st.session_state.ctl_sop = None
    st.session_state.pop("window_bound", None)
    col_gamma.caption("왼쪽에서 영상을 선택하면 영상처리 설정이 나타납니다.")
    active_vp.update(study_uid=study_uid, series_uid=series_uid, sop_uid=None, roi=None)
else:
    try:
        width, height = load_instance_image(sop_uid).size
    except DicomStoreError as e:
        active_error = e.message
        width = height = None

    if active_error:
        st.session_state.ctl_sop = None
        st.session_state.pop("window_bound", None)
        col_gamma.caption("영상을 불러오지 못해 영상처리 설정을 쓸 수 없습니다.")
        active_vp.update(study_uid=study_uid, series_uid=series_uid, sop_uid=sop_uid, roi=None)
    else:
        # 다른 영상으로 바꾸면 이전 영상 기준 ROI 좌표를 초기화한다.
        # (더 작은 영상으로 바뀌었을 때 좌표가 max_value를 넘어 number_input이 깨지는 것도 막는다)
        # (설정 바가 한동안 안 그려지면 Streamlit이 위젯 값을 지우므로, 값이 없을 때도 초기화)
        if st.session_state.get("ctl_sop") != sop_uid:
            st.session_state.ctl_sop = sop_uid
            st.session_state.roi_enabled = False
            for name, default in (("brightness", 0), ("contrast", 1.0), ("invert", False), ("rotation", 0)):
                st.session_state[f"extra_{name}"] = default
            st.session_state.gamma_val = 1.0
            st.session_state.eq_method = "none"
            st.session_state.eq_clip = DEFAULT_CLIP
            _bind_unsharp(None)
            st.session_state.zoom_val = 1.0
            st.session_state.pan_x = st.session_state.pan_y = None
            st.session_state.pop("window_bound", None)
            active_vp["window"] = None
            (st.session_state.roi_x1, st.session_state.roi_y1,
             st.session_state.roi_x2, st.session_state.roi_y2) = _default_roi(width, height)
        if "roi_x1" not in st.session_state:
            (st.session_state.roi_x1, st.session_state.roi_y1,
             st.session_state.roi_x2, st.session_state.roi_y2) = _default_roi(width, height)
        st.session_state.setdefault("roi_enabled", False)
        st.session_state.setdefault("gamma_val", 1.0)
        st.session_state.setdefault("zoom_val", 1.0)
        st.session_state.setdefault("eq_method", "none")
        st.session_state.setdefault("eq_clip", DEFAULT_CLIP)

        with col_reset:
            if st.button("화면 초기화", help="활성 화면의 영상 조작 설정과 ROI를 초기화합니다.",
                         use_container_width=True):
                for name, default in (("brightness", 0), ("contrast", 1.0), ("invert", False), ("rotation", 0)):
                    st.session_state[f"extra_{name}"] = default
                active_vp["window"] = None
                st.session_state.roi_enabled = False
                st.session_state.pop("window_bound", None)
                st.session_state.gamma_val = 1.0
                st.session_state.eq_method = "none"
                st.session_state.eq_clip = DEFAULT_CLIP
                _bind_unsharp(None)
                st.session_state.zoom_val = 1.0
                st.session_state.pan_x = st.session_state.pan_y = None
                (st.session_state.roi_x1, st.session_state.roi_y1,
                 st.session_state.roi_x2, st.session_state.roi_y2) = _default_roi(width, height)
                st.rerun()
        with col_ai:
            current_series = series_by_uid.get(series_uid) or study_series_by_uid[series_uid]
            if current_series.get("derived_from"):
                ai_disabled, ai_help = True, "AI 결과 영상입니다."
            elif not ai_supports(current_series.get("modality")):
                ai_disabled, ai_help = True, f"흉부 X-ray({'/'.join(AI_MODALITIES)}) 영상만 AI 분할 을 지원합니다."
            elif not _can_process(study_uid):
                ai_disabled, ai_help = True, "판독을 시작한(내가 판독 중인) 검사에서만 AI 처리를 할 수 있습니다."
            else:
                ai_disabled, ai_help = False, "활성 화면 영상의 폐·심장을 AI로 분할해 같은 검사의 새 시리즈로 저장합니다."
            st.button(
                "AI 처리",
                on_click=_run_ai,
                args=(study_uid, series_uid, sop_uid),
                disabled=ai_disabled,
                type="primary",
                help=ai_help,
                use_container_width=True,
            )
            if ai_disabled:
                st.caption(ai_help)
        with col_eq:
            # 오른쪽 패널 높이를 줄이도록 평활화 설정은 팝오버 안에 둔다 (현재 방법은 영상 아래 설 명에 표시)
            with st.popover("평활화", use_container_width=True,
                            help="히스토그램 평활화: 밝기 분포를 넓혀 대비를 높입니다. 감마보다 먼저 적용됩니다."):
                eq = st.radio("방법", list(EQUALIZE_METHODS), format_func=EQ_NAMES.get, key="eq_method",
                              help="전역: 영상 전체 분포로 한 번에 / CLAHE: 구역별로 나눠 평활화하고 과한 대비를 제한")
                clip = st.slider("CLAHE clip limit", min_value=0.005, max_value=0.1, step=0.005, format="%.3f",
                                 key="eq_clip", disabled=eq != "clahe",
                                 help="클수록 대비가 강해지고 잡음도 함께 강조됩니다.")
        with col_gamma:
            gamma = st.slider(
                "Gamma",
                min_value=0.1,
                max_value=3.0,
                step=0.1,
                key="gamma_val",
                help="감마 보정 (밝기·명암 조절): <1.0 어두운 영역 밝게, >1.0 어둡게",
            )
        with col_unsharp:
            st.divider()
            st.session_state.setdefault("sharp_enabled", False)
            st.session_state.setdefault("sharp_radius", 2.0)
            st.session_state.setdefault("sharp_amount", 1.0)
            sharp_enabled = st.checkbox("언샤프 마스킹 (선명화)", key="sharp_enabled",
                                        help="원본과 흐린 영상의 차이를 이용해 경계와 세부 구조를 강조합니다.")
            radius = st.slider("블러 반경 (Radius)", 0.5, 5.0, step=0.5,
                               key="sharp_radius", disabled=not sharp_enabled)
            amount = st.slider("선명화 강도 (Amount)", 0.0, 3.0, step=0.1,
                               key="sharp_amount", disabled=not sharp_enabled)
            unsharp = (float(radius), float(amount)) if sharp_enabled else None
        with col_zoom:
            zoom = st.slider("확대 / 축소", min_value=0.5, max_value=MAX_ZOOM, step=0.1, key="zoom_val", format="%.1fx",
                             help="표시 배율. 확대해도 ROI 좌표와 통계는 원본 영상 기준입니다.")

        # 이동: 보이는 영역의 중심 좌표. 범위는 배율에 따라 바뀐다 (1배 이하에서는 여백을 포함해 이동 가능).
        # 배율이 줄어 범위를 벗어난 값은 위젯을 그리기 전에 범위 안으로 당긴다.
        def _pan_slider(column, label, key, size, axis):
            view = _view_size(size, zoom)
            lo, hi = _center_range(size, view)
            st.session_state[key] = _clamp_center(st.session_state.get(key), size, view)
            with column:
                if lo == hi:
                    st.slider(label, 0, 1, 0, disabled=True, key=f"{key}_off",
                              help="확대하면 이동할 수 있습니다.")
                    return lo
                return st.slider(label, min_value=lo, max_value=hi, key=key,
                                 help=f"보이는 영역의 중심 {axis} 좌표 (영상 {size}px 기준)")

        cx = _pan_slider(col_pan_x, "좌우 이동", "pan_x", width, "가로")
        cy = _pan_slider(col_pan_y, "상하 이동", "pan_y", height, "세로")
        with extra_area:
            for name, default in (("brightness", 0), ("contrast", 1.0), ("invert", False), ("rotation", 0)):
                st.session_state.setdefault(f"extra_{name}", active_vp.get(name, default))
            window = None
            try:
                pixels, _ = load_window_pixels(sop_uid)
            except DicomStoreError as e:
                pixels = None
                st.caption(e.message)
            if pixels is not None:
                binding = (patient_key, active, sop_uid)
                saved = active_vp.get("window") if active_vp.get("sop_uid") == sop_uid else None
                low, high = float(pixels.min()), float(pixels.max())
                default_ww, default_wl = saved or (max(1.0, high-low+1), (high+low+1)/2)
                if st.session_state.get("window_bound") != binding:
                    st.session_state.window_enabled = saved is not None
                    st.session_state.window_width, st.session_state.window_level = default_ww, default_wl
                    st.session_state.window_bound = binding
                st.session_state.setdefault("window_enabled", saved is not None)
                # 체크 상태를 덮어쓰지 않는다. 숨겨진 숫자 위젯만 다시 초기화한다.
                st.session_state.setdefault("window_width", default_ww)
                st.session_state.setdefault("window_level", default_wl)
                if st.checkbox("Window/Level 직접 조절", key="window_enabled"):
                    ww = st.number_input("Window Width", min_value=1.0, step=10.0, key="window_width")
                    wl = st.number_input("Window Level", step=10.0, key="window_level")
                    window = (float(ww), float(wl))
            brightness = st.slider("밝기", -100, 100, key="extra_brightness")
            contrast = st.slider("대비", 0.5, 3.0, step=0.1, key="extra_contrast")
            rotation = st.selectbox("회전", [0, 90, 180, 270], key="extra_rotation")
            invert = st.checkbox("흑백 반전", key="extra_invert")
            st.caption("회전은 표시 전용이며 ROI·이동 좌표는 원본 기준입니다.")


        with roi_area:
            st.divider()
            roi_enabled = st.checkbox("ROI 영역 사용", key="roi_enabled")
            roi = None
            if roi_enabled:
                r1, r2 = st.columns(2)
                r3, r4 = st.columns(2)
                with r1:
                    x1 = st.number_input("ROI x1", min_value=0, max_value=width, key="roi_x1")
                with r2:
                    y1 = st.number_input("ROI y1", min_value=0, max_value=height, key="roi_y1")
                with r3:
                    x2 = st.number_input("ROI x2", min_value=0, max_value=width, key="roi_x2")
                with r4:
                    y2 = st.number_input("ROI y2", min_value=0, max_value=height, key="roi_y2")
                roi = (int(x1), int(y1), int(x2), int(y2))
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    st.warning("ROI 시작 좌표는 끝 좌표보다 작아야 합니다.")
                    roi = None

        # 조작 위젯 값을 활성 화면 상태에 반영
        active_vp.update(
            study_uid=study_uid, series_uid=series_uid, sop_uid=sop_uid,
            gamma=float(gamma), roi=roi,
            eq=eq, clip=float(clip), zoom=float(zoom), center=(int(cx), int(cy)),
            brightness=brightness, contrast=contrast, invert=invert, rotation=rotation, window=window, unsharp=unsharp,
        )
        with col_save:
            can_save = _can_process(study_uid)
            st.button(
                "결과 저장",
                on_click=_save_result,
                args=(study_uid, series_uid, sop_uid, active_vp["gamma"], active_vp["roi"],
                      active_vp["eq"], active_vp["clip"], brightness, contrast, invert, rotation, window, unsharp),
                disabled=not can_save,
                help="활성 화면의 평활화·감마·선명화 설정과 ROI 통계를 처리 이력에 저장합니다." if can_save
                else "판독을 시작한(내가 판독 중인) 검사에서만 처리 결과를 저장할 수 있습니다.",
                use_container_width=True,
            )

# ---------------------------------------------------------------- 분할 뷰어 (레이아웃에 따라 1~4칸)
active_stats = None  # (원본 ROI 통계, 보정 ROI 통계) 또는 오류 문자열
with image_area:
    notice = st.session_state.pop("view_notice", None)
    if notice:
        kind, message = notice
        {"error": st.error, "info": st.info, "success": st.success}[kind](message)

    # 보이는 칸만 그린다. 숨겨진 칸의 영상·설정은 그대로 두었다가 레이아웃을 다시 넓히면 보여 준다.
    layout_rows, layout_cols = LAYOUTS[st.session_state.vp_layout_last]
    if view_mode == COMPARE_MODE:
        displayed = [(active, viewports[active])]
        grid = [st.container()]
    else:
        displayed = list(enumerate(viewports[:visible_count]))
        grid = [cell for _ in range(layout_rows) for cell in st.columns(layout_cols)]
    for slot, (i, vp) in enumerate(displayed):
        with grid[slot]:
            vp_series = series_by_uid.get(vp["series_uid"])
            title = _pick_label(vp_series) if vp_series and vp["sop_uid"] else "선택 안 됨"
            if view_mode == SPLIT_MODE:
                st.button(
                    f"{i + 1} · {title}",
                    key=f"vp_select_{i}",
                    on_click=_activate,
                    args=(i,),
                    type="primary" if i == active else "secondary",
                    help="이 화면을 선택하면 왼쪽 영상 선택과 오른쪽 조작이 이 화면에 적용됩니다.",
                    use_container_width=True,
                )
            else:
                st.caption(title)
            if vp["sop_uid"] is None:
                st.caption("화면을 선택한 뒤 왼쪽에서 영상을 고르세요.")
                continue
            try:
                zoom_i = vp.get("zoom", 1.0)
                eq_i = vp.get("eq", "none")
                marks = tuple(marks_by_sop.get(vp["sop_uid"], ())) if st.session_state.ann_show else ()
                shown, orig_stats, proc_stats = _display(vp["sop_uid"], vp["gamma"], vp["roi"], eq_i,
                                                         vp.get("clip", DEFAULT_CLIP), zoom_i, vp.get("center"),
                                                         marks, vp.get("brightness", 0), vp.get("contrast", 1.0),
                                                         vp.get("invert", False), vp.get("rotation", 0), vp.get("window"), vp.get("unsharp"))
            except DicomStoreError as e:
                st.error(e.message)
                if i == active:
                    active_stats = e.message
                continue
            except ValueError as e:
                st.error(f"설정 오류: {e}")
                if i == active:
                    active_stats = f"설정 오류: {e}"
                continue
            caption = f"gamma = {vp['gamma']:.1f}"
            if eq_i != "none":
                caption = f"{EQ_NAMES[eq_i]}" + (f" (clip {vp['clip']:.3f})" if eq_i == "clahe" else "") + ", " + caption
            if vp.get("unsharp") is not None:
                radius_i, amount_i = vp["unsharp"]
                caption += f", 언샤프 (반경 {radius_i:.1f}, 강도 {amount_i:.1f})"
            if zoom_i != 1:
                caption += f", 배율 {zoom_i:.1f}x (중심 {vp['center'][0]}, {vp['center'][1]})" if vp.get("center") \
                    else f", 배율 {zoom_i:.1f}x"
            if vp.get("brightness", 0) or vp.get("contrast", 1.0) != 1.0 or vp.get("invert") or vp.get("rotation", 0):
                caption += f", 밝기 {vp.get('brightness', 0)}, 대비 {vp.get('contrast', 1.0):.1f},  회전 {vp.get('rotation', 0)}°"
                if vp.get("invert"):
                    caption += ", 반전"
            if vp["roi"]:
                caption += ", 빨간색 사각형: ROI"
            if marks:
                caption += ", 노란색 사각형: 병변 주석"
            if view_mode == COMPARE_MODE:
                original_col, processed_col = st.columns(2)
                with original_col:
                    st.markdown("**원본 영상**")
                    try:
                        st.image(_comparison_canvas(load_instance_image(vp["sop_uid"])), use_container_width=True)
                    except DicomStoreError as e:
                        st.error(e.message)
                with processed_col:
                    st.markdown("**조작 결과**")
                    st.image(_comparison_canvas(shown), caption=caption, use_container_width=True)
            else:
                st.image(shown, caption=caption, use_container_width=True)
            if i == active and orig_stats is not None:
                active_stats = (orig_stats, proc_stats)

with info_area:
    if sop_uid is not None and active_error is None:
        st.divider()
        st.subheader("영상 정보")
        info1, info2, info3 = st.columns(3)
        info1.metric("촬영 종류", series_by_uid.get(series_uid, {}).get("modality") or "-")
        info2.metric("영상 너비", width)
        info3.metric("영상 높이", height)

# ---------------------------------------------------------------- 분석 결과 (활성 화면)
# ROI 통계와 히스토그램은 중앙 탭에 표시한다.
with analysis_area:
    active_ctr = ctr_by_result_sop.get(active_vp["sop_uid"])
    if active_ctr:
        st.metric("CTR (심흉곽비)", f"{active_ctr['ctr']:.2f}",
                  help="심장 최대 가로폭 / 흉곽 최대 가로폭. 0.5 초과 시 심비대 의심 기준 (교육용 참고값, 진단 아님)")
        st.caption(f"심장 {active_ctr['heart_width']}px / 흉곽 {active_ctr['thorax_width']}px · "
                   "영상의 자홍선: 심장 폭, 하늘색선: 흉곽 폭")
    st.divider()
    if active_stats is None:
        st.caption(f"화면 {active + 1}: 오른쪽 영상 조작에서 ROI 영역을 사용하면 분석 결과가 나타납니다.")
    elif isinstance(active_stats, str):
        st.caption(f"화면 {active + 1}: {active_stats}")
    else:
        orig_stats, proc_stats = active_stats
        st.caption(f"화면 {active + 1} 분석 결과 · {_pick_label(series_by_uid[active_vp['series_uid']])}")
        st.subheader(f"관심 영역(ROI) 밝기 통계 비교 (크기: {proc_stats['width']} × {proc_stats['height']} px)")

        st.metric(
            label="ROI 평균 밝기 (Mean)",
            value=f"{proc_stats['mean']:.2f}",
            delta=f"{proc_stats['mean'] - orig_stats['mean']:+.2f}",
        )
        st.metric(
            label="ROI 표준편차 (Std)",
            value=f"{proc_stats['std']:.2f}",
            delta=f"{proc_stats['std'] - orig_stats['std']:+.2f}",
        )
        st.metric(
            label="ROI 분산 (Variance)",
            value=f"{proc_stats['variance']:.2f}",
            delta=f"{proc_stats['variance'] - orig_stats['variance']:+.2f}",
        )

        st.subheader("ROI 밝기 분포 히스토그램 (0: 검정 ~ 255: 흰색)")
        hist_data = {
            "원본 픽셀 수": orig_stats["histogram"],
            "보정 후 픽셀 수": proc_stats["histogram"],
        }
        st.bar_chart(hist_data)

# ---------------------------------------------------------------- 판독 (검사 단위: 판독 시작 → 판독문 작성 → 판독 완료)
study_by_uid = {s["study_uid"]: s for s in patient["studies"]}


def _default_reading_study():
    """판독 탭의 처음 검사: 내가 판독 중인 검사 → 판독 대기 검사 → 최근 검사."""
    for uid, state in study_states.items():
        if status_of(state) == READING and state.get("reader_uid") == me.uid:
            return uid
    for uid, state in study_states.items():
        if status_of(state) == WAITING:
            return uid
    return next(iter(study_states))


def _seed(key, value):
    """입력란을 처음 그릴 때만 저장된 값으로 채운다 (작성 중인 내용은 덮어쓰지 않음)."""
    if key not in st.session_state:
        st.session_state[key] = value


def _show_report(report):
    st.markdown("**소견 (Findings)**")
    st.text(report.get("findings") or "-")
    st.markdown("**결론 (Impression)**")
    st.text(report.get("impression") or "-")


with tab_read:
    notice = st.session_state.pop("rd_notice", None)
    if notice:
        {"error": st.error, "success": st.success}[notice[0]](notice[1])

    if st.session_state.get("rd_study") not in study_states:
        st.session_state.rd_study = _default_reading_study()
    rd_uid = st.selectbox(
        "판독 검사",
        list(study_states),
        format_func=lambda u: f"[{STATUS_NAMES[status_of(study_states[u])]}] {_study_label(study_by_uid[u])}",
        key="rd_study",
    )
    rd_state = study_states[rd_uid]
    rd_status = status_of(rd_state)
    rd_actions = reading.allowed_actions(rd_state, me)
    try:
        rd_report = _report(rd_uid) or {}
    except GoogleAPIError:
        rd_report = {}
        st.error("판독문을 불러오지 못했습니다.")

    if rd_status == READING:
        mine = rd_state.get("reader_uid") == me.uid
        st.caption(f"**판독 중** · {'나' if mine else rd_state.get('reader_email') or '-'} · "
                   f"{_format_time(rd_state.get('read_started_at'))} 시작")
    elif rd_status == COMPLETED:
        st.caption(f"**판독 완료** · {rd_report.get('finalized_by') or '-'} · "
                   f"{_format_time(rd_state.get('read_completed_at'))}")
    else:
        st.caption("**판독 대기**")

    if "claim" in rd_actions:
        if rd_report.get("status") == "draft":
            st.caption(f"임시 저장된 판독문이 있습니다 (작성: {rd_report.get('author_email') or '-'}). "
                       "판독을 시작하면 이어서 작성합니다.")
        st.button("판독 시작", type="primary", on_click=_reading_action, args=("claim", rd_uid),
                  help="이 검사를 내 판독으로 잠급니다. 다른 판독의는 판독할 수 없게 됩니다.",
                  use_container_width=True)

    elif "complete" in rd_actions:
        findings_key, impression_key = f"rd_findings_{rd_uid}", f"rd_impression_{rd_uid}"
        _seed(findings_key, rd_report.get("findings", ""))
        _seed(impression_key, rd_report.get("impression", ""))
        st.text_area("소견 (Findings)", key=findings_key, height=150)
        st.text_area("결론 (Impression)", key=impression_key, height=80, help="판독 완료에 필요합니 다.")
        # 이 검사의 병변 주석과 CTR을 소견 문장으로 정리해 넣는다
        summary = []
        for a in (a for a in annotations if a["study_uid"] == rd_uid):
            se = series_by_uid.get(a["series_uid"])
            where = f"{_series_label(se)}, " if se else ""
            summary.append(f"#{a['number']} {a['label']}" + (f": {a['text']}" if a["text"] else "")
                           + f" ({where}영역 {a['roi'][0]},{a['roi'][1]}-{a['roi'][2]},{a['roi'][3]})")
        study_ctr = next((log["features"] for log in logs or []
                          if log.get("study_uid") == rd_uid and (log.get("features") or {}).get("ctr") is not None), None)
        if study_ctr:
            summary.append(f"CTR {study_ctr['ctr']:.2f} (심장 {study_ctr['heart_width']}px / 흉곽 {study_ctr['thorax_width']}px)")
        st.button("주석·CTR을 소견에 추가", on_click=_append_findings, args=(rd_uid, "\n".join(summary)),
                  disabled=not summary, use_container_width=True,
                  help="이 검사의 병변 주석과 최근 CTR을 소견 끝에 붙입니다." if summary
                  else "이 검사에 병변 주석이나 CTR 결과가 없습니다.")
        b_save, b_done = st.columns(2)
        b_save.button("임시 저장", on_click=_reading_action, args=("save", rd_uid), use_container_width=True)
        b_done.button("판독 완료", type="primary", on_click=_reading_action, args=("complete", rd_uid),
                      help="판독문을 확정합니다. 확정 후에는 수정할 수 없고 추가 판독만 덧붙일 수 있습니다.",
                      use_container_width=True)
        st.button("판독 포기", on_click=_reading_action, args=("release", rd_uid),
                  help="판독 대기로 되돌립니다. 임시 저장한 판독문은 남습니다.", use_container_width=True)

    elif rd_status == READING:
        st.info(f"{rd_state.get('reader_email') or '다른 판독의'}님이 판독 중인 검사입니다.")

    if rd_status == COMPLETED:
        _show_report(rd_report)
        try:
            addenda = [r for r in _revisions(rd_uid) if r.get("kind") == "addendum"]
        except GoogleAPIError:
            addenda = []
        for a in addenda:
            st.markdown(f"**추가 판독** · {a.get('actor_email') or '-'} · {_format_time(a.get('at'))}")
            st.text(a.get("text") or "")
        if "addendum" in rd_actions:
            st.text_area("추가 판독", key=f"rd_addendum_{rd_uid}", height=80,
                         help="확정된 판독문은 그대로 두고 내용을 덧붙입니다.")
            st.button("추가 판독 저장", on_click=_reading_action, args=("addendum", rd_uid),
                      use_container_width=True)

    with st.expander("변경 이력"):
        try:
            history = _status_history(rd_uid)
            revisions = _revisions(rd_uid)
        except GoogleAPIError:
            history = revisions = None
            st.error("이력을 불러오지 못했습니다.")
        if history is not None:
            st.caption("판독 상태")
            st.dataframe([
                {
                    "시각": _format_time(h.get("at")),
                    "작업": reading.ACTION_NAMES.get(h.get("action"), h.get("action")),
                    "상태": STATUS_NAMES.get(h.get("to_status"), ""),
                    "실행자": h.get("actor_email") or "",
                    "사유": h.get("reason") or "",
                }
                for h in history
            ], hide_index=True, width="stretch")
            st.caption("판독문")
            st.dataframe([
                {
                    "시각": _format_time(r.get("at")),
                    "종류": reading.REVISION_NAMES.get(r.get("kind"), r.get("kind")),
                    "작성자": r.get("actor_email") or "",
                    "결론": r.get("impression") or r.get("text") or "",
                }
                for r in revisions
            ], hide_index=True, width="stretch")

# ---------------------------------------------------------------- 환자 메모 (검사별 보관, 선택한 영상에 연결 가능)
with tab_note:
    notice = st.session_state.pop("note_notice", None)
    if notice:
        {"error": st.error, "success": st.success}[notice[0]](notice[1])
    st.caption("이 환자의 검사별 메모를 조회하고 남깁니다.")
    if st.session_state.get("note_study") not in study_states:
        st.session_state.note_study = active_vp.get("study_uid") or _default_reading_study()
    note_uid = st.selectbox("메모 대상 검사", list(study_states),
                            format_func=lambda u: _study_label(study_by_uid[u]), key="note_study")
    note_actions = reading.allowed_actions(study_states[note_uid], me)
    try:
        notes = _notes(note_uid)
    except GoogleAPIError:
        notes = []
        st.error("메모를 불러오지 못했습니다.")
    st.markdown(f"**메모** ({len(notes)})")
    for n in notes:
        linked = " · 영상 연결" if n.get("sop_uid") else ""
        st.caption(f"{_format_time(n.get('at'))} · {n.get('actor_email') or '-'}{linked}")
        st.text(n.get("text") or "")
    if "note" in note_actions:
        note_text = st.text_area("메모 입력", key=f"rd_note_text_{note_uid}", placeholder="메모 입력")
        link_sop = active_vp["sop_uid"] if active_vp["study_uid"] == note_uid else None
        if link_sop:
            st.checkbox(f"화면 {active + 1} 영상에 연결", key=f"rd_note_link_{note_uid}", value=True)
        st.button("메모 남기기", on_click=_reading_action, args=("note", note_uid, link_sop),
                  disabled=not note_text.strip(), use_container_width=True)
    else:
        st.info("메모 작성은 해당 검사의 판독 담당자에게 허용됩니다.")

# ---------------------------------------------------------------- 병변 주석 (영상의 ROI 영역에 병변 종류·소견을 단다)
with tab_ann:
    notice = st.session_state.pop("ann_notice", None)
    if notice:
        {"error": st.error, "success": st.success}[notice[0]](notice[1])
    st.toggle("영상에 주석 표시", key="ann_show")
    ann_study, ann_sop, ann_roi = active_vp["study_uid"], active_vp["sop_uid"], active_vp["roi"]
    if ann_sop is None or ann_roi is None:
        st.caption(f"화면 {active + 1}에 영상을 띄우고 오른쪽 ROI로 병변 영역을 잡으면 주석을 달 수 있습니다.")
    elif not _can_annotate(ann_study):
        st.caption("판독을 시작한(내가 판독 중인) 검사의 영상에만 주석을 달 수 있습니다.")
    else:
        st.caption(f"화면 {active + 1}의 현재 ROI ({ann_roi[0]},{ann_roi[1]})-({ann_roi[2]},{ann_roi[3]})를 "
                   "병변으로 표시합니다.")
        st.selectbox("병변 종류", LESION_LABELS, key="ann_label")
        st.text_input("소견", key="ann_text", placeholder="예: 우상엽 1.5cm 결절")
        st.button("주석 추가", type="primary", on_click=_reading_action, use_container_width=True,
                  args=("annotate", ann_study, ann_sop, {"series_uid": active_vp["series_uid"], "roi": ann_roi}))

    st.divider()
    if not annotations:
        st.caption("이 환자의 병변 주석이 없습니다.")
    else:
        def _ann_row(a):
            se = series_by_uid.get(a["series_uid"])
            return {
                "번호": f"#{a['number']}",
                "종류": a["label"],
                "소견": a["text"],
                "영상": _pick_label(se) if se else "",
                "작성자": a.get("actor_email") or "",
                "시각": _format_time(a.get("at")),
            }

        st.caption(f"{len(annotations)}건 · 행을 선택하면 그 병변을 확대해서 볼 수 있습니다.")
        ann_table = st.dataframe([_ann_row(a) for a in annotations], hide_index=True, width="stretch",
                                 on_select="rerun", selection_mode="single-row", key="ann_table")
        picked = ann_table.selection.rows
        if picked and picked[0] < len(annotations):
            ann = annotations[picked[0]]
            st.button(f"화면 {active + 1}에서 보기", on_click=_goto_annotation, args=(ann,), use_container_width=True)
            if _can_annotate(ann["study_uid"]) and ann.get("actor_uid") == me.uid:
                st.button("주석 삭제", on_click=_reading_action, use_container_width=True,
                          args=("delete_annotation", ann["study_uid"], None, ann["id"]))

# ---------------------------------------------------------------- 처리 이력 (이 환자의 모든 검사)
with tab_proc:
    if logs is None:
        st.error("처리 이력을 불러오지 못했습니다.")
    else:
        if not logs:
            st.caption("저장된 처리 이력이 없습니다. 판독 중인 검사에서 '결과 저장' 또는 'AI 처리'를 하면 남습니다.")
        else:
            def _proc_row(log):
                se = series_by_uid.get(log.get("series_uid"))
                features = log.get("features") or {}
                roi = log.get("roi")
                return {
                    "시각": _format_time(log.get("at")),
                    "알고리즘": ALGORITHM_NAMES.get(log.get("algorithm"), log.get("algorithm")),
                    "설정": ", ".join(f"{k}={v}" for k, v in (log.get("params") or {}).items() if v is not None),
                    "ROI": ",".join(map(str, roi)) if roi else "",
                    "CTR": features.get("ctr"),
                    "Mean": features.get("mean"),
                    "Std": features.get("std"),
                    "Variance": features.get("variance"),
                    "영상": _pick_label(se) if se else "",
                    "버전": log.get("version") or "",
                    "실행자": log.get("actor_email") or "",
                }

            st.caption(f"{len(logs)}건 · 행을 선택하면 활성 화면에 다시 띄울 수 있습니다.")
            proc_table = st.dataframe([_proc_row(log) for log in logs], hide_index=True, width="stretch",
                                      on_select="rerun", selection_mode="single-row", key="proc_table")
            picked = proc_table.selection.rows
            if picked and picked[0] < len(logs):
                st.button(f"화면 {active + 1}에 불러오기", on_click=_load_processing, args=(logs[picked[0]],),
                          use_container_width=True)

