import logging

# Monkey-patch gradio_client bug: schema can be bool in JSON Schema
import gradio_client.utils as _gc_utils

_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _patched_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils._json_schema_to_python_type = _patched_json_schema_to_python_type

_orig_get_type = _gc_utils.get_type


def _patched_get_type(schema):
    if isinstance(schema, bool):
        return "Any"
    return _orig_get_type(schema)


_gc_utils.get_type = _patched_get_type

import gradio as gr

from api_client import AIAPIClient
from config import API_BASE_URL, GRADIO_HOST, GRADIO_PORT, GRADIO_ROOT_PATH
from utils import format_health
from tabs import remove, faceblur, segment, inpaint, restore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize API client
client = AIAPIClient(base_url=API_BASE_URL)


def check_health():
    """Check backend health and return formatted status."""
    data = client.health()
    return format_health(data)


# Build Gradio app
with gr.Blocks(
    title="ALTools AI Platform",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown("# ALTools AI Platform\nAI 기반 이미지 처리 서비스")

    with gr.Tabs():
        remove.create_tab(client)
        faceblur.create_tab(client)
        segment.create_tab(client)
        inpaint.create_tab(client)
        restore.create_tab(client)

    # Health check section
    gr.Markdown("---")
    with gr.Row():
        health_btn = gr.Button("서버 상태 확인", size="sm")
        health_output = gr.Textbox(label="서버 상태", lines=4, interactive=False)
    health_btn.click(fn=check_health, inputs=[], outputs=[health_output])


if __name__ == "__main__":
    logger.info(f"Starting Gradio UI - Backend: {API_BASE_URL}")
    demo.launch(server_name=GRADIO_HOST, server_port=GRADIO_PORT, root_path=GRADIO_ROOT_PATH)
