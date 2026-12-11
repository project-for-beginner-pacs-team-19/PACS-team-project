
import streamlit as st
import pydicom
import numpy as np
import hashlib

from PIL import Image
from pydicom.pixels import apply_modality_lut
from pydicom.data import get_testdata_file


st.title("PACS 의료 영상 뷰어", anchor=False)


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


# 로컬 파일 불러오기
def load_local_dicom():

    uploaded_file = st.file_uploader(
        "DICOM 파일 선택",
        type=["dcm", "dicom"]
    )

    if uploaded_file is None:
        st.info("의료 영상 파일을 선택해주세요.")
        st.stop()

    data = uploaded_file.getvalue()

    ds = pydicom.dcmread(uploaded_file)

    file_id = (
        "local",
        hashlib.sha256(data).hexdigest()
    )

    return ds, file_id


# 테스트용 PACS 저장소
def load_test_dicom():

    st.subheader("환자 및 검사 조회")

    st.caption(
        "가상 데이터를 사용하는 테스트 모드입니다."
    )

    patients = {
        "P001": {
            "name": "테스트 환자 A",
            "studies": ["CT 검사 01", "CT 검사 02"]
        },
        "P002": {
            "name": "테스트 환자 B",
            "studies": ["CT 검사 03"]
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

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        patient = st.selectbox(
            "환자 선택",
            filtered,
            format_func=lambda x:
                f"{x} - {patients[x]['name']}"
        )

    with col2:
        study = st.selectbox(
            "검사 선택",
            patients[patient]["studies"],
            key=f"test_study_{patient}"
        )

    with col3:
        series = st.selectbox(
            "시리즈 선택",
            ["Series 1", "Series 2"],
            key=f"test_series_{patient}_{study}"
        )

    with col4:
        instance = st.selectbox(
            "영상 선택",
            ["Image 1", "Image 2", "Image 3"],
            key=f"test_instance_{patient}_{study}_{series}"
        )

    ds = pydicom.dcmread(
        get_testdata_file("CT_small.dcm")
    )

    file_id = (
        "test",
        patient,
        study,
        series,
        instance
    )

    st.success("테스트 영상을 불러왔습니다.")

    return ds, file_id


# 실제 PACS 저장소 불러오기
def load_pacs_dicom():

    # Firebase 설정 확인
    try:
        storage_root = st.secrets["storage"]["dicom_root"]

    except (KeyError, FileNotFoundError):
        st.warning(
            "PACS 저장소 설정이 없습니다. "
            "팀원에게 개발용 Firebase 설정을 받아주세요."
        )
        st.stop()

    from service_modules.authentication import require_role

    # 로그인 및 사용자 권한 확인
    require_role("doctor", "user")

    # 팀의 환자별 접근 권한 정책 확정 전에는
    # 실제 저장소 조회를 기본적으로 비활성화
    if not st.secrets["storage"].get(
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

    st.subheader("환자 및 검사 조회")

    st.caption("비식별화된 개발용 저장소 조회 모드")

    # 환자 목록 조회
    patients = list_patients()

    if not patients:
        st.info("등록된 환자가 없습니다.")
        st.stop()

    # 환자 검색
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

    col1, col2, col3, col4 = st.columns(4)

    # 환자 선택
    with col1:
        patient_key = st.selectbox(
            "환자 선택",
            list(patient_map.keys()),
            format_func=lambda key: (
                f"{patient_map[key].get('patient_id', '')}"
                f" - {patient_map[key].get('name', '')}"
            ),
            key="pacs_patient"
        )

    # 검사 목록 조회
    studies = list_studies(patient_key)

    if not studies:
        st.info("등록된 검사가 없습니다.")
        st.stop()

    study_map = {
        study["study_uid"]: study
        for study in studies
    }

    # 검사 선택
    with col2:
        study_uid = st.selectbox(
            "검사 선택",
            list(study_map.keys()),
            format_func=lambda key: (
                f"{study_map[key].get('study_date', '')} "
                f"{study_map[key].get('description') or '검사'}"
            ),
            key=f"pacs_study_{patient_key}"
        )

    # 시리즈 목록 조회
    series_list = list_series(study_uid)

    if not series_list:
        st.info("등록된 시리즈가 없습니다.")
        st.stop()

    series_map = {
        series["series_uid"]: series
        for series in series_list
    }

    # 시리즈 선택
    with col3:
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

    # 개별 영상 목록 조회
    instances = list_instances(series_uid)

    if not instances:
        st.info("등록된 영상이 없습니다.")
        st.stop()

    instance_map = {
        instance["sop_uid"]: instance
        for instance in instances
    }

    # 영상 선택
    with col4:
        sop_uid = st.selectbox(
            "영상 선택",
            list(instance_map.keys()),
            format_func=lambda key: (
                f"Image "
                f"{instance_map[key].get('instance_number')} "
                f"- {instance_map[key].get('original_filename', '')}"
            ),
            key=f"pacs_instance_{series_uid}"
        )

    # 서버에 저장된 DICOM 파일 읽기
    ds = read_dicom(sop_uid)

    file_id = ("pacs", sop_uid)

    st.success("PACS 저장소에서 영상을 불러왔습니다.")

    return ds, file_id


# 영상 불러오기 방식 선택
source = st.radio(
    "영상 불러오기 방식",
    [
        "로컬 파일",
        "PACS 저장소 (테스트)",
        "PACS 저장소 (실제)"
    ],
    horizontal=True
)


# 선택한 방식에 따라 DICOM 읽기
try:

    if source == "로컬 파일":
        ds, file_id = load_local_dicom()

    elif source == "PACS 저장소 (테스트)":
        ds, file_id = load_test_dicom()

    else:
        ds, file_id = load_pacs_dicom()

    raw = ds.pixel_array

    if raw.ndim != 2 or ds.get("SamplesPerPixel", 1) != 1:
        st.error("단일 프레임 흑백 영상만 지원합니다.")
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
        "파일 형식, 저장소 설정 및 연결 상태를 확인해주세요."
    )
    st.stop()


# 기본 Window Width / Level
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


# 영상 조작 기본 설정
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


st.divider()


# 화면 구성
tools, display = st.columns([1, 3])


# 영상 조작 도구
with tools:

    st.subheader("영상 조작")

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

    st.subheader("Window 설정")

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

    rotation = st.selectbox(
        "회전",
        [0, 90, 180, 270],
        key="rotation"
    )

    invert = st.checkbox(
        "흑백 반전",
        key="invert"
    )


# Window Width / Level 적용
processed = window_image(
    image,
    ww,
    wl
)

if mono1:
    processed = 255 - processed

processed = processed.astype(np.float32)


# 밝기 및 대비 적용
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


# 회전 적용
processed = np.rot90(
    processed,
    k=rotation // 90
)


# 흑백 반전 적용
if invert:
    processed = 255 - processed


# 확대, 축소 및 이동 적용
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


# 원본 및 조작 결과 표시
with display:

    st.subheader("의료 영상")

    left, right = st.columns(2)

    with left:
        st.markdown("**원본 영상**")

        st.image(
            original_view,
            use_container_width=True
        )

    with right:
        st.markdown("**조작 결과**")

        st.image(
            processed_view,
            use_container_width=True
        )

    st.divider()

    st.subheader("영상 정보")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "촬영 종류",
        ds.get("Modality", "Unknown")
    )

    col2.metric(
        "영상 너비",
        ds.get("Columns", 0)
    )

    col3.metric(
        "영상 높이",
        ds.get("Rows", 0)
    )

    st.caption(
        "교육용 의료 영상 뷰어 — 실제 진단용이 아닙니다."
    )
