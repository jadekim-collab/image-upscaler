from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

# Real-ESRGAN 관련 임포트 (HF Spaces에서만 GPU 사용)
try:
    import spaces
    GPU_DECORATOR = spaces.GPU(duration=120)
except ImportError:
    GPU_DECORATOR = lambda fn: fn

try:
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    REALESRGAN_AVAILABLE = True
except ImportError:
    REALESRGAN_AVAILABLE = False

# ---------------------------------------------------------------------------
# A. 모델 초기화 (lazy loading)
# ---------------------------------------------------------------------------
_upsampler = None


def load_model():
    """Real-ESRGAN 4x 모델을 로드합니다. 첫 호출 시 가중치를 자동 다운로드합니다."""
    global _upsampler
    if _upsampler is not None:
        return _upsampler

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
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
# B. 이미지 처리 파이프라인
# ---------------------------------------------------------------------------

def upscale_with_ai(img_bgr: np.ndarray) -> np.ndarray:
    """Real-ESRGAN으로 4배 업스케일링 + 노이즈 제거."""
    upsampler = load_model()
    output, _ = upsampler.enhance(img_bgr, outscale=4)
    return output


def upscale_with_pillow(img_bgr: np.ndarray) -> np.ndarray:
    """Pillow LANCZOS로 4배 업스케일링 (폴백)."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    w, h = pil_img.size
    pil_img = pil_img.resize((w * 4, h * 4), Image.LANCZOS)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def resize_image(img_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """지정된 크기로 리사이즈합니다."""
    return cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)


def process_single(file_path: str, target_w: int | None, target_h: int | None, use_ai: bool) -> tuple[np.ndarray, str]:
    """단일 이미지를 처리하고 (결과 BGR 배열, 상태 메시지)를 반환합니다."""
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {file_path}")

    # 알파 채널이 있으면 BGR로 변환
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    status = ""

    # 업스케일링
    if use_ai and REALESRGAN_AVAILABLE:
        try:
            img = upscale_with_ai(img)
            status = "AI 업스케일링 완료"
        except Exception as e:
            img = upscale_with_pillow(img)
            status = f"AI 업스케일링 실패 → Pillow로 대체 처리 ({e})"
    else:
        img = upscale_with_pillow(img)
        if not REALESRGAN_AVAILABLE and use_ai:
            status = "Real-ESRGAN 미설치 → Pillow로 대체 처리"
        else:
            status = "Pillow 업스케일링 완료"

    # 커스텀 리사이즈
    if target_w and target_h:
        img = resize_image(img, int(target_w), int(target_h))
        status += f" → {int(target_w)}x{int(target_h)}로 리사이즈"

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

def run_pipeline(files, width, height, use_ai):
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

    for i, file_path in enumerate(files):
        try:
            img, status = process_single(file_path, target_w, target_h, use_ai)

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


# GPU 데코레이터 적용
run_pipeline = GPU_DECORATOR(run_pipeline)


# ---------------------------------------------------------------------------
# E. Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="AI 이미지 업스케일러",
) as demo:
    gr.Markdown("# 🖼️ AI 이미지 업스케일러")
    gr.Markdown("이미지를 드래그 앤 드롭으로 업로드하면 AI가 고화질로 변환합니다.")

    with gr.Row():
        # 왼쪽: 입력 영역
        with gr.Column(scale=1):
            file_input = gr.File(
                label="이미지 업로드 (여러 파일 가능)",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )
            with gr.Row():
                width_input = gr.Number(
                    label="가로 크기 (px)",
                    precision=0,
                    minimum=1,
                    maximum=8192,
                )
                height_input = gr.Number(
                    label="세로 크기 (px)",
                    precision=0,
                    minimum=1,
                    maximum=8192,
                )
            gr.Markdown("*비워두면 원본의 4배 크기로 출력됩니다.*")
            ai_toggle = gr.Checkbox(label="AI 업스케일링 사용", value=True)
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
        inputs=[file_input, width_input, height_input, ai_toggle],
        outputs=[gallery, zip_output, status],
    )

# ---------------------------------------------------------------------------
# F. 실행
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch()
