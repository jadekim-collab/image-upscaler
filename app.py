from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

# HF Spaces ZeroGPU 지원 (로컬에서는 무시됨)
try:
    import spaces
    GPU_DECORATOR = spaces.GPU(duration=120)
except ImportError:
    GPU_DECORATOR = lambda fn: fn

# Real-ESRGAN 의존성
try:
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    REALESRGAN_AVAILABLE = True
except ImportError:
    REALESRGAN_AVAILABLE = False


# ---------------------------------------------------------------------------
# A. AI 모델 초기화 (lazy loading)
# ---------------------------------------------------------------------------
_upsampler = None


def load_model():
    """Real-ESRGAN 4x 모델을 로드합니다. 첫 호출 시 가중치를 자동 다운로드합니다."""
    global _upsampler
    if _upsampler is not None:
        return _upsampler

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32,
    )
    use_half = torch.cuda.is_available()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _upsampler = RealESRGANer(
        scale=4,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        model=model,
        tile=256,
        tile_pad=10,
        half=use_half,
        device=device,
    )
    return _upsampler


# ---------------------------------------------------------------------------
# B. 이미지 처리 함수들
# ---------------------------------------------------------------------------

def upscale_with_ai(img: np.ndarray) -> np.ndarray:
    """Real-ESRGAN으로 4배 업스케일링 + 노이즈 제거."""
    upsampler = load_model()
    output, _ = upsampler.enhance(img, outscale=4)
    return output


def upscale_with_lanczos(img: np.ndarray, scale: int) -> np.ndarray:
    """LANCZOS 보간법으로 이미지를 확대합니다 (폴백)."""
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)


def denoise_image(img: np.ndarray, strength: int) -> np.ndarray:
    """노이즈(잡티)를 제거합니다."""
    if strength == 0:
        return img
    h_value = strength * 3
    return cv2.fastNlMeansDenoisingColored(img, None, h_value, h_value, 7, 21)


def sharpen_image(img: np.ndarray, amount: float) -> np.ndarray:
    """언샤프 마스크로 선명도 보정."""
    if amount == 0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def auto_contrast(img: np.ndarray) -> np.ndarray:
    """CLAHE로 자동 대비/밝기 보정."""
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
# C. 단일 이미지 처리
# ---------------------------------------------------------------------------

def process_single(
    file_path: str,
    use_ai: bool,
    denoise_strength: int,
    sharpen_amount: float,
    use_auto_contrast: bool,
    target_w: int | None,
    target_h: int | None,
) -> tuple[np.ndarray, str]:
    """단일 이미지를 처리합니다."""
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {file_path}")

    # 알파 채널/흑백 → BGR 변환
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    original_h, original_w = img.shape[:2]
    steps = []

    # 1. 업스케일링 (AI 우선, 실패 시 Pillow 폴백)
    if use_ai and REALESRGAN_AVAILABLE:
        try:
            img = upscale_with_ai(img)
            steps.append("AI 4배 확대+노이즈제거")
        except Exception as e:
            img = upscale_with_lanczos(img, 4)
            steps.append(f"AI 실패→LANCZOS 4배 확대 ({type(e).__name__})")
    else:
        img = upscale_with_lanczos(img, 4)
        steps.append("LANCZOS 4배 확대")

    # 2. 추가 노이즈 제거
    if denoise_strength > 0:
        labels = {1: "약", 2: "중", 3: "강"}
        img = denoise_image(img, denoise_strength)
        steps.append(f"노이즈제거({labels[denoise_strength]})")

    # 3. 자동 대비 보정
    if use_auto_contrast:
        img = auto_contrast(img)
        steps.append("대비보정")

    # 4. 선명도 보정
    if sharpen_amount > 0:
        img = sharpen_image(img, sharpen_amount)
        steps.append("선명도보정")

    # 5. 커스텀 리사이즈
    if target_w and target_h:
        img = resize_to_target(img, int(target_w), int(target_h))
        steps.append(f"{int(target_w)}x{int(target_h)} 리사이즈")

    final_h, final_w = img.shape[:2]
    status = f"({original_w}x{original_h}→{final_w}x{final_h}) " + " → ".join(steps)
    return img, status


# ---------------------------------------------------------------------------
# D. ZIP 다운로드 헬퍼
# ---------------------------------------------------------------------------

def create_zip(file_paths: list[str]) -> str:
    """처리된 이미지들을 ZIP으로 묶어 반환합니다."""
    zip_path = os.path.join(tempfile.mkdtemp(), "processed_images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in file_paths:
            zf.write(fp, os.path.basename(fp))
    return zip_path


# ---------------------------------------------------------------------------
# E. 메인 파이프라인
# ---------------------------------------------------------------------------

@GPU_DECORATOR
def run_pipeline(files, use_ai, denoise_strength, sharpen_amount, use_auto_contrast, width, height):
    """전체 파이프라인을 실행합니다."""
    if not files:
        return [], None, "⚠️ 이미지를 업로드해 주세요."

    target_w = int(width) if width else None
    target_h = int(height) if height else None

    if (target_w and not target_h) or (not target_w and target_h):
        return [], None, "⚠️ 가로와 세로 크기를 모두 입력해 주세요."

    if (target_w and target_w <= 0) or (target_h and target_h <= 0):
        return [], None, "⚠️ 크기는 0보다 큰 숫자여야 합니다."

    output_dir = tempfile.mkdtemp()
    gallery_images = []
    output_paths = []
    statuses = []

    for file_path in files:
        try:
            img, status = process_single(
                file_path, use_ai, denoise_strength, sharpen_amount,
                use_auto_contrast, target_w, target_h,
            )
            name = Path(file_path).stem
            out_path = os.path.join(output_dir, f"{name}_processed.png")
            cv2.imwrite(out_path, img)

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gallery_images.append(img_rgb)
            output_paths.append(out_path)
            statuses.append(f"✅ {Path(file_path).name}: {status}")
        except Exception as e:
            statuses.append(f"❌ {Path(file_path).name}: 처리 실패 - {e}")

    zip_path = create_zip(output_paths) if output_paths else None

    status_text = f"처리 완료: {len(output_paths)}/{len(files)}개 성공\n\n"
    status_text += "\n".join(statuses)
    return gallery_images, zip_path, status_text


# ---------------------------------------------------------------------------
# F. Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(theme=gr.themes.Soft(), title="AI 이미지 업스케일러") as demo:
    gr.Markdown("# 🖼️ AI 이미지 업스케일러 & 보정 도구")
    gr.Markdown(
        "이미지를 업로드하면 AI가 고화질로 변환하고 자동 보정합니다. "
        "**AI 업스케일링은 원본의 4배 크기로 고화질 변환됩니다.** "
        "필요하면 커스텀 사이즈로 다시 리사이즈할 수 있어요."
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="📁 이미지 업로드 (여러 파일 가능)",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )

            gr.Markdown("### ⚙️ 처리 옵션")

            ai_toggle = gr.Checkbox(
                label="🤖 AI 업스케일링 사용 (Real-ESRGAN 4배)",
                value=True,
                info="끄면 기본 보간법으로 4배 확대됩니다.",
            )
            denoise_input = gr.Slider(
                label="추가 노이즈 제거",
                minimum=0, maximum=3, step=1, value=0,
                info="0=끄기, 1=약하게, 2=보통, 3=강하게 (AI 사용 시 이미 제거되므로 0 권장)",
            )
            sharpen_input = gr.Slider(
                label="선명도 보정",
                minimum=0.0, maximum=2.0, step=0.5, value=0.5,
                info="0=끄기, 0.5=약하게, 1.0=보통, 2.0=강하게",
            )
            contrast_input = gr.Checkbox(label="자동 대비/밝기 보정", value=False)

            gr.Markdown("### 📐 커스텀 리사이즈 (선택)")
            with gr.Row():
                width_input = gr.Number(label="가로 (px)", precision=0, minimum=1, maximum=8192)
                height_input = gr.Number(label="세로 (px)", precision=0, minimum=1, maximum=8192)
            gr.Markdown("*비워두면 4배 확대된 크기 그대로 출력됩니다.*")

            run_btn = gr.Button("🚀 처리 시작", variant="primary", size="lg")
            status = gr.Textbox(label="처리 상태", interactive=False, lines=6)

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
            file_input, ai_toggle, denoise_input, sharpen_input,
            contrast_input, width_input, height_input,
        ],
        outputs=[gallery, zip_output, status],
    )

# ---------------------------------------------------------------------------
# G. 실행
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch()
