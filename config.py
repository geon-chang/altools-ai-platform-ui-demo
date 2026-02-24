import os

# Backend API
API_BASE_URL = os.getenv("API_BASE_URL", "https://10.100.10.61")

# Polling
POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "1.0"))
POLL_TIMEOUT = float(os.getenv("POLL_TIMEOUT", "120.0"))

# HTTP
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "180.0"))
SSL_VERIFY = os.getenv("SSL_VERIFY", "false").lower() == "true"

# Gradio
GRADIO_HOST = os.getenv("GRADIO_HOST", "0.0.0.0")
GRADIO_PORT = int(os.getenv("GRADIO_PORT", "7860"))
GRADIO_ROOT_PATH = os.getenv("GRADIO_ROOT_PATH", "")
