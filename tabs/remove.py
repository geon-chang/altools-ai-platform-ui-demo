import gradio as gr
from PIL import Image

from api_client import AIAPIClient


def create_tab(client: AIAPIClient):
    """Create the background removal tab."""

    def process(image):
        if image is None:
            gr.Warning("이미지를 업로드해주세요.")
            return None
        try:
            pil_image = Image.fromarray(image)
            result = client.remove(pil_image)
            return result
        except Exception as e:
            gr.Warning(f"처리 실패: {e}")
            return None

    with gr.Tab("배경 제거"):
        gr.Markdown("### 배경 제거 (Background Removal)\n이미지의 배경을 자동으로 제거합니다. (BiRefNet)")
        with gr.Row():
            input_image = gr.Image(label="입력 이미지", type="numpy")
            output_image = gr.Image(label="결과", type="pil")
        btn = gr.Button("배경 제거", variant="primary")
        btn.click(fn=process, inputs=[input_image], outputs=[output_image])
