import gradio as gr
from PIL import Image

from api_client import AIAPIClient


def create_tab(client: AIAPIClient):
    """Create the segmentation tab."""

    def process(image):
        if image is None:
            gr.Warning("이미지를 업로드해주세요.")
            return None
        try:
            pil_image = Image.fromarray(image)
            result = client.segment(pil_image)
            return result
        except Exception as e:
            gr.Warning(f"처리 실패: {e}")
            return None

    with gr.Tab("세그멘테이션"):
        gr.Markdown("### 객체 세그멘테이션 (Segmentation)\n이미지에서 객체를 분리하는 마스크를 생성합니다. (YOLOv8)")
        with gr.Row():
            input_image = gr.Image(label="입력 이미지", type="numpy")
            output_image = gr.Image(label="세그멘테이션 마스크", type="pil")
        btn = gr.Button("세그멘테이션", variant="primary")
        btn.click(fn=process, inputs=[input_image], outputs=[output_image])
