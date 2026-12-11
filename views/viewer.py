import streamlit as st
from PIL import Image, UnidentifiedImageError

from service_modules.image_processing import (
    adjust_brightness_gamma,
    analyze_roi,
    draw_roi_box,
)

st.title("교육용 웹 PACS - 영상 뷰어 및 명암/ROI 분석", anchor=False)
st.caption(" ※ 본 시스템의 분석 수치는 교육, 실습용 결과이며 실제 임상 진단을 대체하지 않습니다.")

uploaded_file = st.file_uploader(
    "흉부 X-ray 영상을 업로드하세요 (지원 형식: PNG, JPG, JPEG)",
    type = ["png", "jpg", "jpeg"],
)

if uploaded_file is None:
    st.info("상단에서 X-ray 이미지 파일을 업로드하면 원본 비교 및 ROI 분석 기능이 활성화됩니다.")
    st.stop()

try:
    original_img = Image.open(uploaded_file)
    original_img.load()
except (UnidentifiedImageError, Exception):
    st.error("손상되었거나 읽을 수 없는 이미지 파일입니다. 정상적인 PNG 또는 JPEG 파일을 업로드해주세요.")
    st.stop()

width, height = original_img.size

if "gamma_val" not in st.session_state:
    st.session_state.gamma_val = 1.0
if "roi_x1" not in st.session_state:
    st.session_state.roi_x1 = 0
if "roi_y1" not in st.session_state:
    st.session_state.roi_y1 = 0
if "roi_x2" not in st.session_state:
    st.session_state.roi_x2 = min(150, width)
if "roi_y2" not in st.session_state:
    st.session_state.roi_y2 = min(150, height)

with st.sidebar:
    st.header("영상처리 설정")

    if st.button("설정 및 화면 초기화", use_container_width=True):
        st.session_state.gamma_val = 1.0
        st.session_state.roi_x1 = 0
        st.session_state.roi_y1 = 0
        st.session_state.roi_x2 = min(150, width)
        st.session_state.roi_y2 = min(150, height)
        st.rerun()

    st.subheader("1) 감마 보정 (밝기·명암 조절)")
    gamma = st.slider(
        "Gamma 값 (<1.0: 어두운 영역 밝게, >1.0: 어둡게)",
        min_value=0.1,
        max_value=3.0,
        step=0.1,
        key="gamma_val",
    )

    st.subheader("2) 관심 영역(ROI) 좌표 설정")
    st.caption(f"현재 영상 크기: 가로 {width}px × 세로 {height}px")
    col_x1, col_y1 = st.columns(2)
    with col_x1:
        x1 = st.number_input("시작 X (x1)", min_value=0, max_value=width, key="roi_x1")
    with col_y1:
        y1 = st.number_input("시작 Y (y1)", min_value=0, max_value=height, key="roi_y1")

    col_x2, col_y2 = st.columns(2)
    with col_x2:
        x2 = st.number_input("끝 X (x2)", min_value=0, max_value=width, key="roi_x2")
    with col_y2:
        y2 = st.number_input("끝 Y (y2)", min_value=0, max_value=height, key="roi_y2")

try:
    processed_img = adjust_brightness_gamma(original_img, gamma=gamma)
    orig_boxed = draw_roi_box(original_img, int(x1), int(y1), int(x2), int(y2), color="cyan", line_width=3)
    proc_boxed = draw_roi_box(processed_img, int(x1), int(y1), int(x2), int(y2), color="red", line_width=3)

    orig_stats = analyze_roi(original_img, int(x1), int(y1), int(x2), int(y2))
    proc_stats = analyze_roi(processed_img, int(x1), int(y1), int(x2), int(y2))
except ValueError as e:
    st.error(f"설정 오류: {e}")
    st.stop()

st.subheader("원본 영상 및 감마 보정 결과 비교")
left_col, right_col = st.columns(2)
with left_col:
    st.image(orig_boxed, caption="원본 영상 (하늘색 사각형: ROI)", use_container_width=True)
with right_col:
    st.image(proc_boxed, caption=f"감마 보정 결과 (gamma = {gamma:.1f}, 빨간색 사각형: ROI)", use_container_width=True)

st.divider()
st.subheader(f"관심 영역(ROI) 밝기 통계 비교 (크기: {proc_stats['width']} × {proc_stats['height']} px)")

m1, m2, m3 = st.columns(3)
m1.metric(
    label="ROI 평균 밝기 (Mean)",
    value=f"{proc_stats['mean']:.2f}",
    delta=f"{proc_stats['mean'] - orig_stats['mean']:+.2f}",
)
m2.metric(
    label="ROI 표준편차 (Std)",
    value=f"{proc_stats['std']:.2f}",
    delta=f"{proc_stats['std'] - orig_stats['std']:+.2f}",
)
m3.metric(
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