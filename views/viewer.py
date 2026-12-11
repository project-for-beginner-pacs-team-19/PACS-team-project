
import streamlit as st
import pydicom
import numpy as np
import hashlib
import io

from PIL import Image
from pydicom.pixels import apply_modality_lut
from pydicom.data import get_testdata_file


# 전체 화면 사용
st.set_page_config(layout="wide")


# 뷰어 전용 디자인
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

    st.caption("가상 환자 데이터를 사용합니다.")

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


# 실제 PACS 저장소
def load_pacs_dicom():

    # 저장소 설정 확인
    try:
        storage = st.secrets["storage"]
        storage["dicom_root"]

    except (KeyError, FileNotFoundError):

        st.warning(
            "PACS 저장소 설정이 없습니다. "
            "팀원에게 개발용 Firebase 설정을 받아주세요."
        )

        st.stop()

    # 로그인 및 사용자 권한 확인
    from service_modules.authentication import require_role

    require_role("doctor", "user")

    # 비식별화된 개발용 저장소에서만 테스트
    if not storage.get(
        "enable_viewer_test_access", False
    ):
        st.warning(
            "저장소 조회 테스트가 비활성화되어 있습니다."
        )
        st.stop()

    from service_modules.dicom_reader import (
        list_patients,
        list_studies,
        list_series,
        list_instances,
        read_dicom
    )

    st.caption("개발용 PACS 저장소 조회")

    patients = list_patients()

    if not patients:
        st.info("등록된 환자가 없습니다.")
        st.stop()

    search = st.text_input(
        "환자 이름 또는 ID 검색",
        key="pacs_search"
    ).strip().lower()

    filtered = [
        patient for patient in patients
        if search in str(
            patient.get("patient_id", "")
        ).lower()
        or search in str(
            patient.get("name", "")
        ).lower()
    ]

    if not filtered:
        st.warning("검색 결과가 없습니다.")
        st.stop()

    patient_map = {
        patient["patient_key"]: patient
        for patient in filtered
    }

    patient_key = st.selectbox(
        "환자 선택",
        list(patient_map.keys()),
        format_func=lambda key: (
            f"{patient_map[key].get('patient_id', '')}"
            f" - {patient_map[key].get('name', '')}"
        ),
        key="pacs_patient"
    )

    # 검사 목록
    studies = list_studies(patient_key)

    if not studies:
        st.info("등록된 검사가 없습니다.")
        st.stop()

    study_map = {
        study["study_uid"]: study
        for study in studies
    }

    study_uid = st.selectbox(
        "검사 선택",
        list(study_map.keys()),
        format_func=lambda key: (
            f"{study_map[key].get('study_date', '')} "
            f"{study_map[key].get('description') or '검사'}"
        ),
        key=f"pacs_study_{patient_key}"
    )

    # 시리즈 목록
    series_list = list_series(study_uid)

    if not series_list:
        st.info("등록된 시리즈가 없습니다.")
        st.stop()

    series_map = {
        series["series_uid"]: series
        for series in series_list
    }

    series_uid = st.selectbox(
        "시리즈 선택",
        list(series_map.keys()),
        format_func=lambda key: (
            f"Series "
            f"{series_map[key].get('series_number')} "
            f"{series_map[key].get('modality', '')}"
        ),
        key=f"pacs_series_{study_uid}"
    )

    # 개별 영상 목록
    instances = list_instances(series_uid)

    if not instances:
        st.info("등록된 영상이 없습니다.")
        st.stop()

    labels = [
        f"Image {item.get('instance_number')} "
        f"- {item.get('original_filename', '')}"
        for item in instances
    ]

    # 영상 목록에 따라 고유한 선택 키 생성
    instance_ids = "|".join(
        item["sop_uid"] for item in instances
    )

    group_id = hashlib.sha256(
        instance_ids.encode()
    ).hexdigest()

    key = f"pacs_image_{series_uid}_{group_id}"

    index = select_image(labels, key)

    sop_uid = instances[index]["sop_uid"]

    ds = read_dicom(sop_uid)

    file_id = ("pacs", sop_uid)

    st.success("PACS 영상 로드 완료")

    return ds, file_id, index, len(labels), key


# 화면을 3개의 영역으로 분리
left_panel, center_panel, right_panel = st.columns(
    [1.1, 3.2, 1.1],
    gap="medium"
)


# 왼쪽 패널: 환자 및 검사 선택
with left_panel:

    st.subheader("환자 및 검사")

    st.divider()

    source = st.radio(
        "영상 불러오기 방식",
        [
            "로컬 파일",
            "PACS 저장소 (테스트)",
            "PACS 저장소 (실제)"
        ]
    )

    st.divider()

    try:

        if source == "로컬 파일":

            ds, file_id, index, total, image_key = (
                load_local_dicom()
            )

        elif source == "PACS 저장소 (테스트)":

            ds, file_id, index, total, image_key = (
                load_test_dicom()
            )

        else:

            ds, file_id, index, total, image_key = (
                load_pacs_dicom()
            )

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
    "zoom": 1.0,
    "pan_x": 0,
    "pan_y": 0,
    "brightness": 0,
    "contrast": 1.0,
    "ww": default_width,
    "wl": default_level,
    "rotation": 0,
    "invert": False
}


# 새로운 영상 선택 시 초기화
if (
    st.session_state.get("viewer_file") != file_id
    or any(
        key not in st.session_state
        for key in defaults
    )
):

    st.session_state.viewer_file = file_id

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
        0.5, 3.0,
        step=0.1,
        key="zoom"
    )

    pan_x = st.slider(
        "좌우 이동",
        -256, 256,
        key="pan_x"
    )

    pan_y = st.slider(
        "상하 이동",
        -256, 256,
        key="pan_y"
    )

    brightness = st.slider(
        "밝기",
        -100, 100,
        key="brightness"
    )

    contrast = st.slider(
        "대비",
        0.5, 3.0,
        step=0.1,
        key="contrast"
    )

    st.divider()

    st.markdown("**Window 설정**")

    ww = st.number_input(
        "Window Width",
        min_value=1.0,
        step=10.0,
        key="ww"
    )

    wl = st.number_input(
        "Window Level",
        step=10.0,
        key="wl"
    )

    st.divider()

    rotation = st.selectbox(
        "회전",
        [0, 90, 180, 270],
        key="rotation"
    )

    invert = st.checkbox(
        "흑백 반전",
        key="invert"
    )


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
