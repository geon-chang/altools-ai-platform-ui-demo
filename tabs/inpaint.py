import gradio as gr
from PIL import Image

from api_client import AIAPIClient


def create_tab(client: AIAPIClient):
    """Create the inpainting tab."""

    def process(image, mask):
        if image is None:
            gr.Warning("이미지를 업로드해주세요.")
            return None
        if mask is None:
            gr.Warning("마스크를 업로드해주세요.")
            return None
        try:
            pil_image = Image.fromarray(image)
            pil_mask = Image.fromarray(mask)
            result = client.inpaint(pil_image, pil_mask)
            return result
        except Exception as e:
            gr.Warning(f"처리 실패: {e}")
            return None

    with gr.Tab("인페인팅"):
        gr.Markdown(
            "### 이미지 인페인팅 (Inpainting)\n"
            "마스크 영역의 객체를 자연스럽게 제거합니다. (LAMA)\n\n"
            "**Tip:** 세그멘테이션 탭의 결과를 마스크로 사용할 수 있습니다."
        )
        with gr.Row():
            input_image = gr.Image(label="입력 이미지", type="numpy")
            input_mask = gr.Image(label="마스크", type="numpy")
        output_image = gr.Image(label="인페인팅 결과", type="pil")
        btn = gr.Button("인페인팅", variant="primary")
        btn.click(fn=process, inputs=[input_image, input_mask], outputs=[output_image])
