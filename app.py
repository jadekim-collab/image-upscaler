from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


# ---------------------------------------------------------------------------
# A. 이미지 처리 함수들
# ---------------------------------------------------------------------------

def upscale_image(img: np.ndarray, scale: int) -> np.ndarray:
    """LANCZOS 보간법으로 이미지를 확대합니다."""
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)


def denoise_image(img: np.ndarray, strength: int) -> np.ndarray:
    """노이즈(잡티)를 제거합니다."""
    if strength == 0:
        return img
    # fastNlMeansDenoisingColored: 색상 이미지 전용 노이즈 제거
    h_value = strength * 3  # strength 1=약하게, 2=보통, 3=강하게
    return cv2.fastNlMeansDenoisingColored(img, None, h_value, h_value, 7, 21)


def sharpen_image(img: np.ndarray, amount: float) -> np.ndarray:
    """이미지를 선명하게 보정합니다 (언샤프 마스크)."""
    if amount == 0:
        return img
    # 가우시안 블러 후 원본과의 차이를 강조하여 선명도 향상
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def auto_contrast(img: np.ndarray) -> np.ndarray:
    """자동 대비/밝기 보정 (CLAHE)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    lab = cv2.merge([l_channel, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def resize_to_target(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """지정된 크기로 리사이즈합니다."""
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_LANCZOS4)


# ---------------------------------------------------------------------------
# B. 단일 이미지 처리
# ---------------------------------------------------------------------------

def process_single(
    file_path: str,
    scale: int,
    denoise_strength: int,
    sharpen_amount: float,
    use_auto_contrast: bool,
    target_w: int | None,
    target_h: int | None,
) -> tuple[np.ndarray, str]:
    """단일 이미지를 처리하고 (결과 BGR 배열, 상태 메시지)를 반환합니다."""
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {file_path}")

    # 알파 채널 또는 흑백 처리
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    original_h, original_w = img.shape[:2]
    steps = []

    # 1. 업스케일링
    if scale > 1:
        img = upscale_image(img, scale)
        steps.append(f"{scale}배 확대")

    # 2. 노이즈 제거
    if denoise_strength > 0:
        labels = {1: "약하게", 2: "보통", 3: "강하게"}
        img = denoise_image(img, denoise_strength)
        steps.append(f"노이즈 제거({labels[denoise_strength]})")

    # 3. 자동 대비 보정
    if use_auto_contrast:
        img = auto_contrast(img)
        steps.append("대비 보정")

    # 4. 선명도 보정
    if sharpen_amount > 0:
        img = sharpen_image(img, sharpen_amount)
        steps.append("선명도 보정")

    # 5. 커스텀 리사이즈
    if target_w and target_h:
        img = resize_to_target(img, int(target_w), int(target_h))
        steps.append(f"{int(target_w)}x{int(target_h)} 리사이즈")

    final_h, final_w = img.shape[:2]
    status = " → ".join(steps) if steps else "변경 없음"
    status = f"({original_w}x{original_h} → {final_w}x{final_h}) {status}"

    return img, status


# ---------------------------------------------------------------------------
# C. ZIP 다운로드 헬퍼
# ---------------------------------------------------------------------------

def create_zip(file_paths: list[str]) -> str:
    """처리된 이미지들을 ZIP으로 묶어 반환합니다."""
    zip_path = os.path.join(tempfile.mkdtemp(), "processed_images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in file_paths:
            zf.write(fp, os.path.basename(fp))
    return zip_path


# ---------------------------------------------------------------------------
# D. 메인 파이프라인
# ---------------------------------------------------------------------------

def run_pipeline(files, scale, denoise_strength, sharpen_amount, use_auto_contrast, width, height):
    """전체 파이프라인을 실행합니다."""
    if not files:
        return [], None, "⚠️ 이미지를 업로드해 주세요."

    target_w = int(width) if width else None
    target_h = int(height) if height else None

    if (target_w and not target_h) or (not target_w and target_h):
        return [], None, "⚠️ 가로와 세로 크기를 모두 입력해 주세요."

    if target_w and target_w <= 0 or target_h and target_h <= 0:
        return [], None, "⚠️ 크기는 0보다 큰 숫자여야 합니다."

    output_dir = tempfile.mkdtemp()
    gallery_images = []
    output_paths = []
    statuses = []

    for file_path in files:
        try:
            img, status = process_single(
                file_path, scale, denoise_strength, sharpen_amount,
                use_auto_contrast, target_w, target_h,
            )
            # 결과 저장
            name = Path(file_path).stem
            out_path = os.path.join(output_dir, f"{name}_processed.png")
            cv2.imwrite(out_path, img)

            # 갤러리용 RGB 변환
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gallery_images.append(img_rgb)
            output_paths.append(out_path)
            statuses.append(f"✅ {Path(file_path).name}: {status}")
        except Exception as e:
            statuses.append(f"❌ {Path(file_path).name}: 처리 실패 - {e}")

    # ZIP 생성
    zip_path = create_zip(output_paths) if output_paths else None

    status_text = f"처리 완료: {len(output_paths)}/{len(files)}개 성공\n\n"
    status_text += "\n".join(statuses)

    return gallery_images, zip_path, status_text


# ---------------------------------------------------------------------------
# E. Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="이미지 업스케일러 & 보정 도구",
) as demo:
    gr.Markdown("# 🖼️ 이미지 업스케일러 & 보정 도구")
    gr.Markdown("이미지를 드래그 앤 드롭으로 업로드하면 고화질로 변환하고 자동 보정합니다.")

    with gr.Row():
        # 왼쪽: 입력 영역
        with gr.Column(scale=1):
            file_input = gr.File(
                label="📁 이미지 업로드 (여러 파일 가능)",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )

            gr.Markdown("### ⚙️ 처리 옵션")

            scale_input = gr.Slider(
                label="확대 배율",
                minimum=1,
                maximum=4,
                step=1,
                value=2,
                info="1 = 원본 유지, 2 = 2배, 3 = 3배, 4 = 4배",
            )
            denoise_input = gr.Slider(
                label="노이즈 제거 강도",
                minimum=0,
                maximum=3,
                step=1,
                value=1,
                info="0 = 끄기, 1 = 약하게, 2 = 보통, 3 = 강하게",
            )
            sharpen_input = gr.Slider(
                label="선명도 보정",
                minimum=0.0,
                maximum=2.0,
                step=0.5,
                value=0.5,
                info="0 = 끄기, 0.5 = 약하게, 1.0 = 보통, 2.0 = 강하게",
            )
            contrast_input = gr.Checkbox(
                label="자동 대비/밝기 보정",
                value=True,
            )

            gr.Markdown("### 📐 커스텀 리사이즈 (선택)")
            with gr.Row():
                width_input = gr.Number(
                    label="가로 (px)",
                    precision=0,
                    minimum=1,
                    maximum=8192,
                )
                height_input = gr.Number(
                    label="세로 (px)",
                    precision=0,
                    minimum=1,
                    maximum=8192,
                )
            gr.Markdown("*비워두면 확대 배율만큼 크기가 늘어납니다.*")

            run_btn = gr.Button("🚀 처리 시작", variant="primary", size="lg")
            status = gr.Textbox(label="처리 상태", interactive=False, lines=6)

        # 오른쪽: 결과 영역
        with gr.Column(scale=2):
            gallery = gr.Gallery(
                label="처리 결과",
                columns=3,
                height="auto",
                object_fit="contain",
            )
            zip_output = gr.File(label="📦 전체 다운로드 (ZIP)")

    run_btn.click(
        fn=run_pipeline,
        inputs=[
            file_input, scale_input, denoise_input, sharpen_input,
            contrast_input, width_input, height_input,
        ],
        outputs=[gallery, zip_output, status],
    )

# ---------------------------------------------------------------------------
# F. 실행
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
