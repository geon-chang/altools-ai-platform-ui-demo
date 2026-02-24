import io
import logging
import time

import httpx
from PIL import Image

from config import API_BASE_URL, POLL_INTERVAL, POLL_TIMEOUT, REQUEST_TIMEOUT, SSL_VERIFY

logger = logging.getLogger(__name__)


class AIAPIClient:
    """Client for ALTools AI Platform backend API.

    Supports both sync mode (direct response) and async mode (task_id polling).
    Mode is auto-detected from the HTTP response status code (200 vs 202).
    """

    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(
            base_url=self.base_url,
            timeout=REQUEST_TIMEOUT,
            verify=SSL_VERIFY,
        )

    def health(self) -> dict:
        """Check backend health status."""
        try:
            resp = self.client.get("/health")
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {"status": "unreachable", "error": str(e)}

    def _poll_task(self, task_id: str) -> dict:
        """Poll task status until completion or timeout."""
        start = time.time()
        while time.time() - start < POLL_TIMEOUT:
            resp = self.client.get(f"/api/v1/tasks/{task_id}")
            resp.raise_for_status()
            data = resp.json()
            status = data.get("status")

            if status == "completed":
                return data
            elif status == "failed":
                error = data.get("error", "Unknown error")
                raise RuntimeError(f"Task failed: {error}")

            time.sleep(POLL_INTERVAL)

        raise TimeoutError(f"Task {task_id} timed out after {POLL_TIMEOUT}s")

    def _download_result(self, result_url: str) -> bytes:
        """Download result image from MinIO presigned URL."""
        # presigned URL may point to internal MinIO, use separate client
        with httpx.Client(timeout=60.0, verify=SSL_VERIFY) as dl_client:
            resp = dl_client.get(result_url)
            resp.raise_for_status()
            return resp.content

    def _submit_and_get_result(self, endpoint: str, files: dict) -> httpx.Response:
        """Submit request and handle sync/async mode automatically."""
        resp = self.client.post(endpoint, files=files)

        if resp.status_code == 200:
            # Sync mode: direct response
            return resp
        elif resp.status_code == 202:
            # Async mode: poll for result
            data = resp.json()
            task_id = data["task_id"]
            logger.info(f"Task submitted: {task_id}, polling...")
            result = self._poll_task(task_id)

            # Build a fake response with the result data
            fake_resp = httpx.Response(
                status_code=200,
                json=result,
            )
            return fake_resp
        else:
            resp.raise_for_status()
            return resp

    def remove(self, image: Image.Image) -> Image.Image:
        """Remove background from image."""
        img_bytes = _pil_to_bytes(image)
        files = {"image": ("image.png", img_bytes, "image/png")}

        resp = self._submit_and_get_result("/api/v1/remove", files)

        if resp.headers.get("content-type", "").startswith("image/"):
            return Image.open(io.BytesIO(resp.content))
        else:
            # Async result with URL
            data = resp.json()
            result_bytes = self._download_result(data["result_url"])
            return Image.open(io.BytesIO(result_bytes))

    def faceblur(self, image: Image.Image) -> dict:
        """Detect faces in image. Returns face detection data."""
        img_bytes = _pil_to_bytes(image)
        files = {"image": ("image.png", img_bytes, "image/png")}

        resp = self._submit_and_get_result("/api/v1/faceblur", files)

        data = resp.json()
        # Sync mode returns {"status": "Success", "faceDetectionData": [...]}
        # Async mode returns {"status": "completed", "data": [...]}
        if "faceDetectionData" in data:
            return data["faceDetectionData"]
        elif "data" in data:
            return data["data"]
        else:
            return data

    def segment(self, image: Image.Image) -> Image.Image:
        """Generate segmentation mask for image."""
        img_bytes = _pil_to_bytes(image)
        files = {"image": ("image.png", img_bytes, "image/png")}

        resp = self._submit_and_get_result("/api/v1/segment", files)

        if resp.headers.get("content-type", "").startswith("image/"):
            return Image.open(io.BytesIO(resp.content))
        else:
            data = resp.json()
            result_bytes = self._download_result(data["result_url"])
            return Image.open(io.BytesIO(result_bytes))

    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        """Inpaint image using mask."""
        img_bytes = _pil_to_bytes(image)
        mask_bytes = _pil_to_bytes(mask)
        files = {
            "image": ("image.png", img_bytes, "image/png"),
            "mask": ("mask.png", mask_bytes, "image/png"),
        }

        resp = self._submit_and_get_result("/api/v1/inpaint", files)

        if resp.headers.get("content-type", "").startswith("image/"):
            return Image.open(io.BytesIO(resp.content))
        else:
            data = resp.json()
            result_bytes = self._download_result(data["result_url"])
            return Image.open(io.BytesIO(result_bytes))

    def restore(self, image: Image.Image) -> Image.Image:
        """Restore and upscale face in image."""
        img_bytes = _pil_to_bytes(image)
        files = {"image": ("image.png", img_bytes, "image/png")}

        resp = self._submit_and_get_result("/api/v1/restore", files)

        if resp.headers.get("content-type", "").startswith("image/"):
            return Image.open(io.BytesIO(resp.content))
        else:
            data = resp.json()
            result_bytes = self._download_result(data["result_url"])
            return Image.open(io.BytesIO(result_bytes))

    def close(self):
        """Close the HTTP client."""
        self.client.close()


def _pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Convert PIL Image to bytes."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    buf.seek(0)
    return buf.read()
