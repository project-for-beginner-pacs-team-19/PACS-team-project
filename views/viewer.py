
import streamlit as st
import pydicom
import numpy as np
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


# 영상 불러오기 방식 선택
source = st.radio(
    "영상 불러오기 방식",
    ["로컬 파일", "PACS 저장소 (테스트)"],
    horizontal=True
)


try:

    # 로컬 DICOM 파일 불러오기
    if source == "로컬 파일":

        uploaded_file = st.file_uploader(
            "DICOM 파일 선택",
            type=["dcm", "dicom"]
        )

        if uploaded_file is None:
            st.info("의료 영상 파일을 선택해주세요.")
            st.stop()

        ds = pydicom.dcmread(uploaded_file)

        file_id = (
            "local",
            uploaded_file.name,
            str(ds.get("SOPInstanceUID", "")),
            uploaded_file.size
        )

    # PACS 저장소 테스트 모드
    else:

        st.subheader("환자 및 검사 조회")

        st.caption(
            "가상 데이터를 사용하는 테스트 모드입니다."
        )

        # 가상 환자 데이터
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

        # 환자 검색
        search = st.text_input(
            "환자 이름 또는 ID 검색"
        )

        filtered = [
            key for key, value in patients.items()
            if search.lower() in key.lower()
            or search.lower() in value["name"].lower()
        ]

        if not filtered:
            st.warning("검색 결과가 없습니다.")
            st.stop()

        # 환자, 검사, 시리즈, 영상 선택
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
                key=f"study_{patient}"
            )

        with col3:
            series = st.selectbox(
                "시리즈 선택",
                ["Series 1", "Series 2"],
                key=f"series_{patient}_{study}"
            )

        with col4:
            instance = st.selectbox(
                "영상 선택",
                ["Image 1", "Image 2", "Image 3"],
                key=f"instance_{patient}_{study}_{series}"
            )

        # Firebase 연동 전까지 테스트 영상 사용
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

    # DICOM 픽셀 데이터 읽기
    raw = ds.pixel_array

    if raw.ndim != 2 or ds.get("SamplesPerPixel", 1) != 1:
        st.error("단일 프레임 흑백 영상만 지원합니다.")
        st.stop()

    # CT 등의 픽셀값 변환
    image = apply_modality_lut(
        raw, ds
    ).astype(np.float32)

except Exception:
    st.error("DICOM 파일을 읽을 수 없습니다.")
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


# 새로운 영상을 선택하면 설정 초기화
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


# 초기화 함수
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


# 원본과 처리 결과 표시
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

    # 영상 정보 표시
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
