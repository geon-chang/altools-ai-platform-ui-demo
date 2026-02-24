import json

import gradio as gr
from PIL import Image

from api_client import AIAPIClient
from utils import draw_bounding_boxes


def create_tab(client: AIAPIClient):
    """Create the face detection tab."""

    def process(image):
        if image is None:
            gr.Warning("이미지를 업로드해주세요.")
            return None, ""
        try:
            pil_image = Image.fromarray(image)
            detections = client.faceblur(pil_image)

            # Draw bounding boxes on image
            result_image = draw_bounding_boxes(pil_image, detections)

            # Format JSON
            result_json = json.dumps(
                {"faceDetectionData": detections},
                indent=2,
                ensure_ascii=False,
            )
            return result_image, result_json
        except Exception as e:
            gr.Warning(f"처리 실패: {e}")
            return None, str(e)

    with gr.Tab("얼굴 감지"):
        gr.Markdown("### 얼굴 감지 (Face Detection)\n이미지에서 얼굴 위치를 감지합니다. (ONNX Face Detection)")
        with gr.Row():
            input_image = gr.Image(label="입력 이미지", type="numpy")
            output_image = gr.Image(label="감지 결과", type="pil")
        output_json = gr.Textbox(label="감지 데이터 (JSON)", lines=5)
        btn = gr.Button("얼굴 감지", variant="primary")
        btn.click(fn=process, inputs=[input_image], outputs=[output_image, output_json])
