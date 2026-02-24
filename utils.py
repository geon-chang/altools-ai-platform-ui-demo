import io

from PIL import Image, ImageDraw


def draw_bounding_boxes(image: Image.Image, detections: list) -> Image.Image:
    """Draw bounding boxes on image from face detection results.

    Args:
        image: Original PIL image
        detections: List of dicts with x, y, width, height keys

    Returns:
        Image with bounding boxes drawn
    """
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)

    for det in detections:
        x = det.get("x", 0)
        y = det.get("y", 0)
        w = det.get("width", 0)
        h = det.get("height", 0)

        # Draw rectangle
        draw.rectangle(
            [x, y, x + w, y + h],
            outline="red",
            width=3,
        )
        # Label
        label = f"Face ({w}x{h})"
        draw.text((x, max(0, y - 15)), label, fill="red")

    return img


def format_health(health_data: dict) -> str:
    """Format health check data for display."""
    status = health_data.get("status", "unknown")
    mode = health_data.get("mode", "unknown")

    icon = {"ok": "🟢", "degraded": "🟡", "error": "🔴", "unreachable": "⚫"}.get(status, "⚪")

    lines = [f"{icon} Status: {status} | Mode: {mode}"]

    # GPU info (sync mode)
    gpu = health_data.get("gpu")
    if gpu:
        name = gpu.get("name", "N/A")
        lines.append(f"GPU: {name}")
        if gpu.get("vram_total_mb"):
            lines.append(f"VRAM: {gpu['vram_used_mb']}MB / {gpu['vram_total_mb']}MB")

    # Models (sync mode)
    models = health_data.get("models", {})
    if models:
        model_parts = []
        for name, info in models.items():
            s = info if isinstance(info, str) else info.get("status", "?")
            model_parts.append(f"{name}: {s}")
        lines.append("Models: " + " | ".join(model_parts))

    # Redis/MinIO (async mode)
    redis_info = health_data.get("redis")
    if redis_info:
        lines.append(f"Redis: {redis_info.get('status', 'unknown')}")
    minio_info = health_data.get("minio")
    if minio_info:
        lines.append(f"MinIO: {minio_info.get('status', 'unknown')}")

    # Workers (async mode)
    workers = health_data.get("workers", {})
    if workers and isinstance(workers, dict):
        worker_status = workers.get("status")
        if worker_status:
            lines.append(f"Workers: {worker_status}")
        else:
            worker_names = [k for k in workers.keys()]
            lines.append(f"Workers: {len(worker_names)} online")

    # Error
    error = health_data.get("error")
    if error:
        lines.append(f"Error: {error}")

    return "\n".join(lines)
