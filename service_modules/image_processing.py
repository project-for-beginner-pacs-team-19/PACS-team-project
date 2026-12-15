import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def _validate_image(image: Image.Image) -> None:
    if image is None or not isinstance(image, Image.Image):
        raise ValueError("유효한 이미지 파일이 아닙니다.")
    if image.width == 0 or image.height == 0:
        raise ValueError("가로 또는 세로 크기가 0인 빈 이미지는 처맇할 수 없습니다.")

def _validate_roi(image: Image.Image, x1: int, y1: int, x2: int, y2: int) -> None:
    _validate_image(image)
    width, height = image.size

    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        raise ValueError(
            f"ROI 좌표가 이미지 크기(가로 {width}, 세로 {height})를 벗어났습니다."
        )
    if x1 >= x2 or y1 >= y2:
        raise ValueError(
            "ROI의 시작 좌표(x1, y1)는 끝 좌표(x2, y2)보다 작아야 합니다."
        )

def adjust_brightness_gamma(image: Image.Image, gamma: float = 1.0) -> Image.Image:

    _validate_image(image)

    if gamma <= 0:
        raise ValueError("감마(gamma) 값은 0보다 커야 합니다. (권장 범위: 0.1 ~ 5.0)")
    
    img_array = np.array(image, dtype=np.float32)
    normalized = img_array / 255.0
    corrected = np.power(normalized, gamma) * 255.0
    result_array = np.clip(corrected, 0, 255).astype(np.uint8)
    
    return Image.fromarray(result_array)

def analyze_roi(image: Image.Image, x1: int, y1: int, x2: int, y2: int) -> dict:

    _validate_roi(image, x1, y1, x2, y2)

    gray_array = np.array(image.convert("L"), dtype=np.uint8)
    roi = gray_array[y1:y2, x1:x2]

    mean_val = float(np.mean(roi))
    std_val = float(np.std(roi))
    var_val = float(np.var(roi))
    hist_counts, _ = np.histogram(roi, bins=256, range=(0, 256))

    return {
        "bbox": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
        "width": int(x2 - x1),
        "height": int(y2 - y1),
        "mean": round(mean_val, 2),
        "std": round(std_val, 2),
        "variance": round(var_val, 2),
        "histogram": hist_counts.tolist(),
    }

def draw_roi_box(
    image: Image.Image,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str = "red",
    line_width: int = 3,
) -> Image.Image:

    _validate_roi(image, x1, y1, x2, y2)

    boxed_image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(boxed_image)
    draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
    return boxed_image

def apply_unsharp_mask(
    image: Image.Image,
    radius: float = 2.0,
    amount: float = 1.0,
) -> Image.Image:
    
    if radius <= 0:
        raise ValueError("블러 반경(radius)은 0보다 커야 합니다.")
    if amount < 0:
        raise ValueError("선명화 강도(amount)는 0 이상이어야 합니다.")

    working_img = image if image.mode in ("L", "RGB") else image.convert("RGB")

    if amount == 0:
        return working_img.copy()

    orig_arr = np.array(working_img, dtype=np.float32)
    blurred_img = working_img.filter(ImageFilter.GaussianBlur(radius=radius))
    blur_arr = np.array(blurred_img, dtype=np.float32)

    sharpened_arr = orig_arr + amount * (orig_arr - blur_arr)
    sharpened_arr = np.clip(sharpened_arr, 0, 255).astype(np.uint8)

    return Image.fromarray(sharpened_arr, mode=working_img.mode)