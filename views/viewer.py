import pathlib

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
)
from service_modules.session import Session

VIEWER_ROLE = "doctor"  # 판독의
Session.require_role(VIEWER_ROLE)
me = Session.actor()
st.button("logout", on_click= Session.sign_out)

css_path = pathlib.Path(__file__).resolve().parent.parent / "css" / "viewer.css"
css = css_path.read_text(encoding="utf-8")
st.html(f"<style>{css}</style>")

# 화면 분할 레이아웃: 이름 → (행, 열). 화면 상태는 최대 4칸을 유지하고, 레이아웃에 따라 앞에서부터 보여 준다.
LAYOUTS = {"1×1": (1, 1), "2×1": (2, 1), "1×2": (1, 2), "2×2": (2, 2)}
DEFAULT_LAYOUT = "2×2"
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
INTENSITY_ALGORITHM, INTENSITY_VERSION = "intensity", "1"
AI_ALGORITHM = "ai_segmentation"
ALGORITHM_NAMES = {
    INTENSITY_ALGORITHM: "명암 보정 (평활화·감마) + ROI 통계",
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
def _render(sop_uid, gamma, roi, eq="none", clip=DEFAULT_CLIP, brightness=0, contrast=1.0, invert=False, window=None):
    """화면 하나의 표시 영상과 ROI 통계. 슬라이더를 움직일 때 바뀌지 않은 화면은 다시 계산하지 않는다.

    처리 순서: 히스토그램 평활화(eq: none/global/clahe, clip: CLAHE clip limit) → 감마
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
    if roi is None:
        return processed, None, None
    shown = draw_roi_box(processed, *roi, color="red", line_width=3)
    return shown, analyze_roi(original, *roi), analyze_roi(processed, *roi)


def _view_size(size, zoom):
    """배율에 따라 화면에 보이는 영역의 크기(px). 배율 1이면 영상 전체."""
    return max(1, round(size / zoom))


def _center_range(size, view):
    """보이는 영역이 영상 밖으로 나가지 않는 중심 좌표 범위 (lo, hi). 배율 1이면 lo == hi."""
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
def _display(sop_uid, gamma, roi, eq, clip, zoom, center, marks=(), brightness=0, contrast=1.0, invert=False, rotation=0, window=None):
    """_render 결과에 병변 주석 상자를 그리고, 배율·중심에 맞춰 잘라 확대한 표시 영상.
    통계는 확대·주석과 무관 (원본 좌표 기준 ROI).

    center: (cx, cy) 원본 영상 좌표, None이면 영상 가운데
    marks : 병변 주석 ((번호, x1, y1, x2, y2), ...)
    """
    shown, orig_stats, proc_stats = _render(sop_uid, gamma, roi, eq, clip, brightness, contrast, invert, window)
    if marks:
        shown = _draw_marks(shown, marks)
    if zoom <= 1:
        return shown.rotate(rotation, expand=True), orig_stats, proc_stats
    width, height = shown.size
    view_w, view_h = _view_size(width, zoom), _view_size(height, zoom)
    cx, cy = center or (None, None)
    left = _clamp_center(cx, width, view_w) - view_w // 2
    top = _clamp_center(cy, height, view_h) - view_h // 2
    crop = shown.crop((left, top, left + view_w, top + view_h))
    # 잘라낸 영역이 화면보다 작으면 브라우저가 흐리게 늘리지 않도록 미리 키운다 (긴 변 ZOOM_OUTPUT px)
    scale = ZOOM_OUTPUT / max(view_w, view_h)
    if scale > 1:
        crop = crop.resize((round(view_w * scale), round(view_h * scale)), Image.Resampling.BICUBIC)
    return crop.rotate(rotation, expand=True), orig_stats, proc_stats


# 판독 상태·판독문·이력 (다른 판독의가 바꿀 수 있어 짧게 캐시, 내가 바꾸면 _clear_reading_caches로 비운다)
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
# vp_active      : 선택된(활성) 화면 번호. 왼쪽 영상 선택·상단 설정 바는 활성 화면에 적용된다.
# ctl_bound      : 상단·왼쪽 조작 위젯이 어느 (환자, 화면)의 값으로 채워져 있는지
# ctl_sop        : 조작 위젯이 마지막으로 본 영상 (영상이 바뀌면 ROI를 초기화하기 위해)
st.session_state.setdefault("viewer_patient", None)
st.session_state.setdefault("worklist_nonce", 0)
# vp_layout      : 화면 분할 레이아웃(위젯 값), vp_layout_last: 마지막으로 유효했던 레이아웃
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
            "brightness": 0, "contrast": 1.0, "invert": False, "rotation": 0}


def _open_patient(patient):
    st.session_state.viewer_patient = patient
    st.session_state.viewports = None
    st.session_state.vp_active = 0
    st.session_state.ctl_bound = None
    st.session_state.rd_study = None  # 판독 탭의 검사는 아래에서 기본값(내 판독 중 → 대기 → 최근)으로


def _back_to_worklist():
    st.session_state.viewer_patient = None
    st.session_state.worklist_nonce += 1


def _activate(index):
    st.session_state.vp_active = index


def _run_ai(study_uid, series_uid, sop_uid):
    """AI 처리 버튼 콜백. 결과는 view_notice에 남기고, 성공하면 결과 영상을 빈 화면(없으면 옆 화면)에 띄운다.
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
    if _visible_count() == 1:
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


def _save_result(study_uid, series_uid, sop_uid, gamma, roi, eq, clip, brightness=0, contrast=1.0, invert=False, rotation=0, window=None):
    """결과 저장 버튼 콜백: 활성 화면의 명암 보정 설정(평활화·감마)·ROI와 ROI 통계를 처리 이력에 남긴다."""
    if not Session.allowed(VIEWER_ROLE, force=True):  # 데이터를 바꾸는 작업이라 세션을 즉시 재검증
        return  # 세션이 무효면 로그인 화면으로, 역할이 바뀌었으면 맞는 페이지로 다음 실행에서 app.py가 보낸다
    actor = Session.actor()
    try:
        _, orig_stats, proc_stats = _render(sop_uid, gamma, roi, eq, clip, brightness, contrast, invert, window)
    except DicomStoreError as e:
        st.session_state.view_notice = ("error", e.message)
        return
    except ValueError as e:
        st.session_state.view_notice = ("error", f"설정 오류: {e}")
        return

    def stats(s):
        return {k: round(float(s[k]), 4) for k in ("mean", "std", "variance")}

    try:
        reading.record_processing(
            study_uid, actor, series_uid=series_uid, sop_uid=sop_uid,
            algorithm=INTENSITY_ALGORITHM, version=INTENSITY_VERSION,
            params={"equalize": eq, "clip_limit": round(clip, 3) if eq == "clahe" else None, "gamma": round(gamma, 2), "brightness": brightness, "contrast": contrast, "invert": invert, "rotation": rotation, "window": list(window) if window else None},
            roi=roi, features={**stats(proc_stats), "original": stats(orig_stats)},
        )
    except ReadingError as e:
        _clear_reading_caches()
        st.session_state.view_notice = ("error", e.message)
        return
    _processing.clear()
    st.session_state.view_notice = ("success", "처리 결과(평활화·감마·ROI·통계)를 처리 이력에 저장했습니다.")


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
    notice_key = "ann_notice" if action in ("annotate", "delete_annotation") else "rd_notice"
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
            linked = sop_uid if ss.get("rd_note_link") else None
            reading.add_note(study_uid, actor, ss["rd_note_text"], sop_uid=linked)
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
        ss.rd_note_text = ""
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
    }
    st.session_state.ctl_bound = None
    st.session_state.view_notice = ("info", f"병변 주석 #{ann['number']}을 화면 {active + 1}에 띄웠습니다.")


def _load_processing(log):
    """처리 이력 한 건을 활성 화면에 다시 띄운다 (AI는 결과 영상, 명암 보정은 원본 영상 + 저장된 설정·ROI)."""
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
              "invert": bool(params.get("invert", False)), "rotation": int(params.get("rotation", 0)), "window": tuple(params["window"]) if params.get("window") else None}
    viewports[active] = vp
    st.session_state.ctl_bound = None  # 조작 위젯을 불러온 값으로 다시 채운다
    st.session_state.view_notice = ("info", f"처리 이력을 화면 {active + 1}에 불러왔습니다.")


# ================================================================ 워크리스트 화면
if st.session_state.viewer_patient is None:
    try:
        studies = _studies()
    except GoogleAPIError:
        st.error("검사 목록을 불러오지 못했습니다. 잠시 후 다시 시도해주세요.")
        st.stop()

    if not studies:
        st.info("저장된 검사가 없습니다. 방사선사 페이지에서 DICOM 파일을 업로드하면 여기서 선택할 수 있습니다.")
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
               "환자를 선택하면 그 환자의 모든 검사가 뷰어에 열립니다.")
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

# 탑: 영상처리 설정 바 / 바디: 영상 선택(1) | 분할 뷰어(6) | 환자 정보·분석 결과(2)
# 영상 선택 → 영상 로드 순서로 값이 정해져야 하므로, 자리를 먼저 만들고 나중에 채운다.
top_bar = st.container()
st.divider()
pick_col, view_col, side_col = st.columns([1, 6, 2])

with side_col:
    st.button("← 워크리스트", on_click=_back_to_worklist, use_container_width=True)
    st.caption(_patient_summary(patient))
    tab_read, tab_ann, tab_roi, tab_proc = st.tabs(["판독", "병변 주석", "ROI 분석", "처리 이력"])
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
    logs.sort(key=lambda log: (log.get("at") is None, log.get("at")), reverse=True)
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
if st.session_state.vp_active >= visible_count:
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
    st.session_state.zoom_val = active_vp.get("zoom", 1.0)
    st.session_state.pan_x, st.session_state.pan_y = active_vp.get("center") or (None, None)
    if active_vp["roi"] is None:
        st.session_state.ctl_sop = None  # 아래에서 영상 크기에 맞춰 ROI 초기화
    else:
        st.session_state.ctl_sop = active_vp["sop_uid"]
        (st.session_state.roi_x1, st.session_state.roi_y1,
         st.session_state.roi_x2, st.session_state.roi_y2) = active_vp["roi"]

# ---------------------------------------------------------------- 세부 영상 선택 (활성 화면)
with pick_col:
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
        prev, nxt = st.columns(2)
        def _navigate(uid):
            st.session_state.ctl_instance = uid
        prev.button("이전", on_click=_navigate, args=(ids[max(0, index-1)],), disabled=index == 0)
        nxt.button("다음", on_click=_navigate, args=(ids[min(len(ids)-1, index+1)],), disabled=index == len(ids)-1)
        st.caption(f"{index+1} / {len(ids)}")

# ---------------------------------------------------------------- 탑: 화면 분할 + 영상처리 설정 바 (활성 화면)
# (설명 문구는 각 요소의 ? 툴팁으로 옮김)
with top_bar:
    (col_layout, col_reset, col_ai, col_save, col_eq, col_gamma, col_zoom, col_pan_x, col_pan_y,
     col_x1, col_y1, col_x2, col_y2) = st.columns(
        [2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1], vertical_alignment="bottom"
    )
with col_layout:
    st.segmented_control(
        "화면 분할",
        list(LAYOUTS),
        key="vp_layout",
        on_change=_on_layout_change,
        help="행×열. 1×1: 한 화면, 2×1: 위아래 2칸, 1×2: 좌우 2칸, 2×2: 4칸",
    )

active_error = None
if sop_uid is None:
    col_gamma.caption("왼쪽에서 영상을 선택하면 영상처리 설정이 나타납니다.")
    active_vp.update(study_uid=study_uid, series_uid=series_uid, sop_uid=None, roi=None)
else:
    try:
        width, height = load_instance_image(sop_uid).size
    except DicomStoreError as e:
        active_error = e.message
        width = height = None

    if active_error:
        col_gamma.caption("영상을 불러오지 못해 영상처리 설정을 쓸 수 없습니다.")
        active_vp.update(study_uid=study_uid, series_uid=series_uid, sop_uid=sop_uid, roi=None)
    else:
        # 다른 영상으로 바꾸면 이전 영상 기준 ROI 좌표를 초기화한다.
        # (더 작은 영상으로 바뀌었을 때 좌표가 max_value를 넘어 number_input이 깨지는 것도 막는다)
        # (설정 바가 한동안 안 그려지면 Streamlit이 위젯 값을 지우므로, 값이 없을 때도 초기화)
        if st.session_state.get("ctl_sop") != sop_uid or "roi_x1" not in st.session_state:
            st.session_state.ctl_sop = sop_uid
            (st.session_state.roi_x1, st.session_state.roi_y1,
             st.session_state.roi_x2, st.session_state.roi_y2) = _default_roi(width, height)
            st.session_state.zoom_val = 1.0
            st.session_state.pan_x = st.session_state.pan_y = None
        st.session_state.setdefault("gamma_val", 1.0)
        st.session_state.setdefault("zoom_val", 1.0)
        st.session_state.setdefault("eq_method", "none")
        st.session_state.setdefault("eq_clip", DEFAULT_CLIP)

        with col_reset:
            if st.button("초기화", help="활성 화면의 평활화·감마·확대·ROI 좌표를 처음 값으로 되돌립니다.",
                         use_container_width=True):
                for name, default in (("brightness", 0), ("contrast", 1.0), ("invert", False), ("rotation", 0)):
                    st.session_state[f"extra_{name}"] = default
                active_vp["window"] = None
                st.session_state.pop("window_bound", None)
                st.session_state.gamma_val = 1.0
                st.session_state.eq_method = "none"
                st.session_state.eq_clip = DEFAULT_CLIP
                st.session_state.zoom_val = 1.0
                st.session_state.pan_x = st.session_state.pan_y = None
                (st.session_state.roi_x1, st.session_state.roi_y1,
                 st.session_state.roi_x2, st.session_state.roi_y2) = _default_roi(width, height)
                st.rerun()
        with col_ai:
            current_series = series_by_uid[series_uid]
            if current_series.get("derived_from"):
                ai_disabled, ai_help = True, "AI 결과 영상입니다."
            elif not ai_supports(current_series.get("modality")):
                ai_disabled, ai_help = True, f"흉부 X-ray({'/'.join(AI_MODALITIES)}) 영상만 AI 분할을 지원합니다."
            elif not _can_process(study_uid):
                ai_disabled, ai_help = True, "판독을 시작한(내가 판독 중인) 검사에서만 AI 처리를 할 수 있습니다."
            else:
                ai_disabled, ai_help = False, "활성 화면 영상의 폐·심장을 AI로 분할해 같은 검사의 새 시리즈로 저장합니다."
            st.button(
                "AI 처리",
                on_click=_run_ai,
                args=(study_uid, series_uid, sop_uid),
                disabled=ai_disabled,
                help=ai_help,
                use_container_width=True,
            )
        with col_eq:
            # 상단 바 높이를 늘리지 않도록 평활화 설정은 팝오버 안에 둔다 (현재 방법은 영상 아래 설명에 표시)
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
        with col_zoom:
            zoom = st.slider("확대", min_value=1.0, max_value=MAX_ZOOM, step=0.5, key="zoom_val", format="%.1fx",
                             help="표시 배율. 확대해도 ROI 좌표와 통계는 원본 영상 기준입니다.")

        # 이동: 보이는 영역의 중심 좌표. 범위는 배율에 따라 바뀐다 (배율이 클수록 넓어지고, 1배면 이동 없음).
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

        cx = _pan_slider(col_pan_x, "이동 X", "pan_x", width, "가로")
        cy = _pan_slider(col_pan_y, "이동 Y", "pan_y", height, "세로")
        with col_x1:
            x1 = st.number_input("ROI x1", min_value=0, max_value=width, key="roi_x1",
                                 help=f"ROI 시작 X (영상 가로 {width}px)")
        with col_y1:
            y1 = st.number_input("ROI y1", min_value=0, max_value=height, key="roi_y1",
                                 help=f"ROI 시작 Y (영상 세로 {height}px)")
        with col_x2:
            x2 = st.number_input("ROI x2", min_value=0, max_value=width, key="roi_x2",
                                 help=f"ROI 끝 X (영상 가로 {width}px)")
        with col_y2:
            y2 = st.number_input("ROI y2", min_value=0, max_value=height, key="roi_y2",
                                 help=f"ROI 끝 Y (영상 세로 {height}px)")

        with pick_col:
            with st.expander("추가 영상 조작"):
                for name, default in (("brightness", 0), ("contrast", 1.0), ("invert", False), ("rotation", 0)):
                    st.session_state.setdefault(f"extra_{name}", active_vp.get(name, default))
                window = None
                try:
                    pixels, _ = load_window_pixels(sop_uid)
                except DicomStoreError as e:
                    pixels = None
                    st.caption(e.message)
                if pixels is not None:
                    if st.session_state.get("window_bound") != (patient_key, active, sop_uid):
                        saved = active_vp.get("window") if active_vp.get("sop_uid") == sop_uid else None
                        low, high = float(pixels.min()), float(pixels.max())
                        st.session_state.window_enabled = saved is not None
                        st.session_state.window_width, st.session_state.window_level = saved or (max(1.0, high-low+1), (high+low+1)/2)
                        st.session_state.window_bound = (patient_key, active, sop_uid)
                    if st.checkbox("Window/Level 직접 조절", key="window_enabled"):
                        ww = st.number_input("Window Width", min_value=1.0, step=10.0, key="window_width")
                        wl = st.number_input("Window Level", step=10.0, key="window_level")
                        window = (float(ww), float(wl))
                    else:
                        st.session_state.pop("window_bound", None)
                brightness = st.slider("밝기", -100, 100, key="extra_brightness")
                contrast = st.slider("대비", 0.5, 3.0, step=0.1, key="extra_contrast")
                rotation = st.selectbox("회전", [0, 90, 180, 270], key="extra_rotation")
                invert = st.checkbox("흑백 반전", key="extra_invert")
                st.caption("회전은 표시 전용이며 ROI·이동 좌표는 원본 기준입니다.")

        # 조작 위젯 값을 활성 화면 상태에 반영
        active_vp.update(
            study_uid=study_uid, series_uid=series_uid, sop_uid=sop_uid,
            gamma=float(gamma), roi=(int(x1), int(y1), int(x2), int(y2)),
            eq=eq, clip=float(clip), zoom=float(zoom), center=(int(cx), int(cy)),
            brightness=brightness, contrast=contrast, invert=invert, rotation=rotation, window=window,
        )
        with col_save:
            can_save = _can_process(study_uid)
            st.button(
                "결과 저장",
                on_click=_save_result,
                args=(study_uid, series_uid, sop_uid, active_vp["gamma"], active_vp["roi"],
                      active_vp["eq"], active_vp["clip"], brightness, contrast, invert, rotation, window),
                disabled=not can_save,
                help="활성 화면의 평활화·감마·ROI와 ROI 통계를 처리 이력에 저장합니다." if can_save
                else "판독을 시작한(내가 판독 중인) 검사에서만 처리 결과를 저장할 수 있습니다.",
                use_container_width=True,
            )

# ---------------------------------------------------------------- 분할 뷰어 (레이아웃에 따라 1~4칸)
active_stats = None  # (원본 ROI 통계, 보정 ROI 통계) 또는 오류 문자열
with view_col:
    notice = st.session_state.pop("view_notice", None)
    if notice:
        kind, message = notice
        {"error": st.error, "info": st.info, "success": st.success}[kind](message)

    # 보이는 칸만 그린다. 숨겨진 칸의 영상·설정은 그대로 두었다가 레이아웃을 다시 넓히면 보여 준다.
    layout_rows, layout_cols = LAYOUTS[st.session_state.vp_layout_last]
    grid = [cell for _ in range(layout_rows) for cell in st.columns(layout_cols)]
    for i, vp in enumerate(viewports[:visible_count]):
        with grid[i]:
            vp_series = series_by_uid.get(vp["series_uid"])
            title = _pick_label(vp_series) if vp_series and vp["sop_uid"] else "선택 안 됨"
            st.button(
                f"{i + 1} · {title}",
                key=f"vp_select_{i}",
                on_click=_activate,
                args=(i,),
                type="primary" if i == active else "secondary",
                help="이 화면을 선택하면 왼쪽 영상 선택과 상단 설정이 이 화면에 적용됩니다.",
                use_container_width=True,
            )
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
                                                         vp.get("invert", False), vp.get("rotation", 0), vp.get("window"))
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
            if zoom_i > 1:
                caption += f", 확대 {zoom_i:.1f}x (중심 {vp['center'][0]}, {vp['center'][1]})" if vp.get("center") \
                    else f", 확대 {zoom_i:.1f}x"
            if vp.get("brightness", 0) or vp.get("contrast", 1.0) != 1.0 or vp.get("invert") or vp.get("rotation", 0):
                caption += f", 밝기 {vp.get('brightness', 0)}, 대비 {vp.get('contrast', 1.0):.1f}, 회전 {vp.get('rotation', 0)}°"
                if vp.get("invert"):
                    caption += ", 반전"
            if vp["roi"]:
                caption += ", 빨간색 사각형: ROI"
            if marks:
                caption += ", 노란색 사각형: 병변 주석"
            st.image(shown, caption=caption, use_container_width=True)
            if i == active and orig_stats is not None:
                active_stats = (orig_stats, proc_stats)

# ---------------------------------------------------------------- 분석 결과 (활성 화면)
# 열 폭이 좁아서 통계 3개는 가로 3칸 대신 세로로 쌓는다.
with analysis_area:
    active_ctr = ctr_by_result_sop.get(active_vp["sop_uid"])
    if active_ctr:
        st.metric("CTR (심흉곽비)", f"{active_ctr['ctr']:.2f}",
                  help="심장 최대 가로폭 / 흉곽 최대 가로폭. 0.5 초과 시 심비대 의심 기준 (교육용 참고값, 진단 아님)")
        st.caption(f"심장 {active_ctr['heart_width']}px / 흉곽 {active_ctr['thorax_width']}px · "
                   "영상의 자홍선: 심장 폭, 하늘색선: 흉곽 폭")
    st.divider()
    if active_stats is None:
        st.caption(f"화면 {active + 1}: 영상을 선택하면 ROI 분석 결과가 나타납니다.")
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
        st.text_area("결론 (Impression)", key=impression_key, height=80, help="판독 완료에 필요합니다.")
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

    # 메모: 판독 중인 담당자가 남기고, 활성 화면 영상이 같은 검사면 그 영상에 연결할 수 있다
    st.divider()
    try:
        notes = _notes(rd_uid)
    except GoogleAPIError:
        notes = []
    st.markdown(f"**메모** ({len(notes)})")
    for n in notes:
        linked = " · 영상 연결" if n.get("sop_uid") else ""
        st.caption(f"{_format_time(n.get('at'))} · {n.get('actor_email') or '-'}{linked}")
        st.text(n.get("text") or "")
    if "note" in rd_actions:
        st.text_input("메모 입력", key="rd_note_text", label_visibility="collapsed", placeholder="메모 입력")
        link_sop = active_vp["sop_uid"] if active_vp["study_uid"] == rd_uid else None
        if link_sop:
            st.checkbox(f"화면 {active + 1} 영상에 연결", key="rd_note_link", value=True)
        st.button("메모 남기기", on_click=_reading_action, args=("note", rd_uid, link_sop),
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

# ---------------------------------------------------------------- 병변 주석 (영상의 ROI 영역에 병변 종류·소견을 단다)
with tab_ann:
    notice = st.session_state.pop("ann_notice", None)
    if notice:
        {"error": st.error, "success": st.success}[notice[0]](notice[1])
    st.toggle("영상에 주석 표시", key="ann_show")
    ann_study, ann_sop, ann_roi = active_vp["study_uid"], active_vp["sop_uid"], active_vp["roi"]
    if ann_sop is None or ann_roi is None:
        st.caption(f"화면 {active + 1}에 영상을 띄우고 상단 ROI로 병변 영역을 잡으면 주석을 달 수 있습니다.")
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
