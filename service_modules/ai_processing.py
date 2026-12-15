"""AI 처리: OpenCXR로 흉부 X-ray의 폐·심장을 분할하고, 결과를 같은 검사의 새 시리즈(DICOM)로 저장한다.

결과 영상 = 원본(흑백) 위에 폐(초록)·심장(주황) 영역을 반투명으로 칠하고 경계선을 그린 RGB 영상
          + CTR(심흉곽비) 측정선(심장 최대 가로폭: 자홍, 흉곽 최대 가로폭: 하늘색)과 값.

CTR = 심장 최대 가로폭 / 흉곽(폐 바깥쪽 경계 사이) 최대 가로폭. 분할 마스크로 계산한 교육용 참고값이다.

- 모델: opencxr.algorithms.lung_seg / heart_seg (U-Net, 512×512 입력, 내부에서 크기 맞춤)
- 가중치(약 750MB)는 처음 쓸 때 GitHub에서 .venv 안으로 내려받는다.
- 모델은 서버 프로세스당 한 번만 올리고(st.cache_resource), 동시에 여러 요청이 와도 하나씩 돌린다(Lock).
- tensorflow는 무거우므로 실제로 AI를 돌릴 때 처음 import한다 (뷰어 페이지 로딩을 느리게 하지 않게).
"""

import importlib.metadata
import importlib.util
import threading

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from service_modules import db
from service_modules.dicom_store import load_instance_image, store_derived_image

# 흉부 X-ray(정면) 전용 모델이므로 CR/DX 영상에만 돌린다.
SUPPORTED_MODALITIES = ("CR", "DX")

LUNG_COLOR = (0, 200, 0)      # 초록
HEART_COLOR = (255, 140, 0)   # 주황
FILL_ALPHA = 0.3
CONTOUR_WIDTH = 3
HEART_LINE_COLOR = (255, 0, 255)    # 자홍
THORAX_LINE_COLOR = (0, 190, 255)   # 하늘색
CTR_VERSION = "1"                   # CTR 계산·표시 방식이 바뀌면 올린다 (결과 시리즈가 새로 만들어짐)

_run_lock = threading.Lock()


class AIError(Exception):
    def __init__(self, message):
        self.message = message
        super().__init__(message)


def is_ready():
    return importlib.util.find_spec("opencxr") is not None


def model_name():
    """결과 시리즈 이름·UID에 쓰인다. 버전이 바뀌면 다른 AI 시리즈로 저장된다."""
    return f"OpenCXR Lung/Heart Seg {importlib.metadata.version('opencxr')} + CTR v{CTR_VERSION}"


def supports(modality):
    return modality in SUPPORTED_MODALITIES


@st.cache_resource(show_spinner="AI 모델을 불러오는 중... (처음 한 번은 가중치를 내려받아 몇 분 걸릴 수 있습니다)")
def _load_models():
    import opencxr  # tensorflow를 함께 불러오므로 여기서만 import

    return {
        "lung": opencxr.load(opencxr.algorithms.lung_seg),
        "heart": opencxr.load(opencxr.algorithms.heart_seg),
    }


def _segment(algorithm, gray):
    """OpenCXR 분할 실행. gray: (행, 열) uint8 → 같은 크기의 bool 마스크.

    OpenCXR은 (x, y) 순서 배열을 받으므로 전치해서 넣고, 결과도 다시 전치한다.
    (아무것도 못 찾으면 OpenCXR이 전치 없이 0 배열을 돌려주므로 그 경우는 빈 마스크로 처리)
    """
    mask = algorithm.run(np.transpose(gray).astype(np.float32))
    if not np.any(mask):
        return np.zeros(gray.shape, dtype=bool)
    return np.transpose(mask) > 0


def _overlay(gray, masks):
    """흑백 영상 위에 (마스크, 색) 목록을 반투명 채우기 + 경계선으로 그린 RGB 영상."""
    rgb = np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)
    for mask, color in masks:
        color = np.array(color, dtype=np.float32)
        rgb[mask] = rgb[mask] * (1 - FILL_ALPHA) + color * FILL_ALPHA
        contour = mask & ~binary_erosion(mask, iterations=CONTOUR_WIDTH)
        rgb[contour] = color
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB")


def measure_ctr(lung, heart):
    """폐·심장 마스크(bool, 같은 크기)로 CTR을 잰다. 잴 수 없으면 None.

    - 심장 폭: 심장 마스크의 가장 왼쪽 열 ~ 가장 오른쪽 열 (최대 가로 직경)
    - 흉곽 폭: 행마다 폐 마스크의 가장 왼쪽 ~ 가장 오른쪽 폭을 재고 그중 최대인 행 (최대 흉곽 내경)
    - 폐가 한쪽만 잡혀 흉곽 폭이 심장을 양쪽으로 감싸지 못하면 잘못된 값이므로 None
    반환: {"ctr", "heart_width", "thorax_width", "heart_line": [x1, y, x2, y], "thorax_line": [...]} (px)
    """
    if not lung.any() or not heart.any():
        return None
    heart_cols = np.flatnonzero(heart.any(axis=0))
    heart_rows = np.flatnonzero(heart.any(axis=1))
    h_left, h_right = int(heart_cols[0]), int(heart_cols[-1])
    h_row = int((heart_rows[0] + heart_rows[-1]) // 2)

    has_lung = lung.any(axis=1)
    left = np.argmax(lung, axis=1)
    right = lung.shape[1] - 1 - np.argmax(lung[:, ::-1], axis=1)
    widths = np.where(has_lung, right - left, -1)
    t_row = int(np.argmax(widths))
    t_left, t_right = int(left[t_row]), int(right[t_row])
    if not (t_left < h_left and h_right < t_right):
        return None

    heart_width = h_right - h_left + 1
    thorax_width = t_right - t_left + 1
    return {
        "ctr": round(heart_width / thorax_width, 3),
        "heart_width": heart_width,
        "thorax_width": thorax_width,
        "heart_line": [h_left, h_row, h_right, h_row],
        "thorax_line": [t_left, t_row, t_right, t_row],
    }


def _draw_ctr(image, ctr):
    """오버레이 영상에 CTR 측정선과 값을 그린다."""
    draw = ImageDraw.Draw(image)
    width = image.width
    line_width = max(2, width // 300)
    for line, color in ((ctr["thorax_line"], THORAX_LINE_COLOR), (ctr["heart_line"], HEART_LINE_COLOR)):
        x1, y, x2, _ = line
        draw.line([(x1, y), (x2, y)], fill=color, width=line_width)
        tick = line_width * 4  # 양 끝 눈금
        for x in (x1, x2):
            draw.line([(x, y - tick), (x, y + tick)], fill=color, width=line_width)
    font = ImageFont.load_default(size=max(12, width // 30))
    margin = width // 50
    draw.text((margin, margin), f"CTR {ctr['ctr']:.2f}", fill=(255, 255, 0), font=font,
              stroke_width=max(1, line_width // 2), stroke_fill=(0, 0, 0))
    return image


def process(image):
    """원본 영상(PIL) → (폐·심장 분할 오버레이 + CTR 측정선 영상(PIL RGB), CTR 측정값 dict 또는 None)."""
    gray = np.asarray(image.convert("L"))
    models = _load_models()
    with _run_lock:
        lung = _segment(models["lung"], gray)
        heart = _segment(models["heart"], gray)
    if not lung.any() and not heart.any():
        raise AIError("폐·심장 영역을 찾지 못했습니다. 흉부 정면 X-ray인지 확인해주세요.")
    overlay = _overlay(gray, [(lung, LUNG_COLOR), (heart, HEART_COLOR)])
    ctr = measure_ctr(lung, heart)
    if ctr is not None:
        _draw_ctr(overlay, ctr)
    return overlay, ctr


def _modality_of(sop_uid):
    instance = db.get_instance(sop_uid)
    if instance is None:
        return None
    series = db.get_series(instance.get("series_uid") or "")
    return series.get("modality") if series else None


def run_on_instance(sop_uid, actor):
    """영상 하나를 AI 처리하고 저장 결과(dict, dicom_store.store_dicom 형식)에 "ctr"(측정값 또는 None)을 더해 반환한다.

    모델 미설치·지원하지 않는 영상·모델 오류는 AIError, 저장소 문제는 DicomStoreError.
    """
    if not is_ready():
        raise AIError("AI 모델(opencxr)이 설치되어 있지 않습니다.")
    if not supports(_modality_of(sop_uid)):
        raise AIError(f"흉부 X-ray({'/'.join(SUPPORTED_MODALITIES)}) 영상만 AI 분할을 지원합니다.")

    source = load_instance_image(sop_uid)
    try:
        result, ctr = process(source.copy())  # 캐시된 원본 이미지를 바꾸지 못하게 복사본을 넘긴다
    except AIError:
        raise
    except Exception as e:  # 모델 내부 오류가 뷰어 전체를 깨뜨리지 않게
        raise AIError(f"AI 처리 중 오류가 발생했습니다. ({type(e).__name__})")

    return {**store_derived_image(sop_uid, result, actor, model_name()), "ctr": ctr}
