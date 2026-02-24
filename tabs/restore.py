import gradio as gr
from PIL import Image

from api_client import AIAPIClient


def create_tab(client: AIAPIClient):
    """Create the face restoration tab."""

    def process(image):
        if image is None:
            gr.Warning("이미지를 업로드해주세요.")
            return None
        try:
            pil_image = Image.fromarray(image)
            result = client.restore(pil_image)
            return result
        except Exception as e:
            gr.Warning(f"처리 실패: {e}")
            return None

    with gr.Tab("얼굴 복원"):
        gr.Markdown("### 얼굴 복원 (Face Restoration)\n저해상도 얼굴을 복원하고 2배 업스케일합니다. (GFPGANv1.4 + RealESRGAN)")
        with gr.Row():
            input_image = gr.Image(label="입력 이미지", type="numpy")
            output_image = gr.Image(label="복원 결과", type="pil")
        btn = gr.Button("얼굴 복원", variant="primary")
        btn.click(fn=process, inputs=[input_image], outputs=[output_image])
