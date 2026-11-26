"""Minimal RunPod Serverless worker for Wan 2.1 text-to-video scene clips.

The model is loaded once per worker and kept on its GPU. It generates at
480p; YCORE Video Studio conforms each returned MP4 to the selected project
resolution during its final FFmpeg export.
"""
from __future__ import annotations

import base64
import math
import os
import subprocess
import tempfile
from pathlib import Path

# RunPod's Serverless Hugging Face model-cache integration mounts cached
# snapshots here. Configure this before importing Transformers/Diffusers so
# every Hugging Face component uses the endpoint cache instead of downloading
# the ~29 GB repository again inside a billable scene-generation job.
RUNPOD_MODEL_CACHE = Path("/runpod-volume/huggingface-cache/hub")
if RUNPOD_MODEL_CACHE.parent.parent.exists():
    os.environ["HF_HOME"] = str(RUNPOD_MODEL_CACHE.parent)
    os.environ["HF_HUB_CACHE"] = str(RUNPOD_MODEL_CACHE)
    os.environ["TRANSFORMERS_CACHE"] = str(RUNPOD_MODEL_CACHE)
else:
    # Local container fallback. This worker intentionally does not download
    # model weights at request time; pre-populate this directory before use.
    local_cache = Path(os.getenv("HF_HUB_CACHE", "/workspace/huggingface/hub"))
    os.environ["HF_HOME"] = str(local_cache.parent)
    os.environ["HF_HUB_CACHE"] = str(local_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(local_cache)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import runpod
import torch
import ftfy  # diffusers 0.33.1 Wan prompt_clean refers to this optional dependency
import imageio_ffmpeg
from diffusers import WanPipeline
from diffusers.utils import export_to_video


MODEL_ID = os.getenv("WAN_MODEL_ID", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
PIPE = None


def _cached_model_snapshot() -> Path | None:
    """Return the endpoint-cached snapshot, or None if it is not ready."""
    cache = Path(os.environ["HF_HUB_CACHE"])
    repo_cache = cache / ("models--" + MODEL_ID.replace("/", "--"))
    snapshots = repo_cache / "snapshots"
    if not snapshots.is_dir():
        return None
    for snapshot in sorted(snapshots.iterdir(), reverse=True):
        if snapshot.is_dir() and (snapshot / "model_index.json").is_file():
            return snapshot
    return None


def load_pipeline():
    global PIPE
    if PIPE is None:
        if not torch.cuda.is_available():
            raise RuntimeError("Wan worker requires a CUDA GPU, but CUDA is unavailable.")
        capability = torch.cuda.get_device_capability(0)
        # Probe an actual kernel on the assigned GPU. This catches CUDA images
        # that build successfully but cannot execute on the scheduled device.
        probe = (torch.ones(1, device="cuda") + 1).item()
        if probe != 2.0:
            raise RuntimeError(f"CUDA kernel smoke test failed on capability {capability}.")
        print(f"CUDA worker ready: {torch.cuda.get_device_name(0)} capability={capability}", flush=True)
        snapshot = _cached_model_snapshot()
        if snapshot is None:
            raise RuntimeError(
                f"Cached Wan model '{MODEL_ID}' is not available in "
                f"{os.environ['HF_HUB_CACHE']}. Attach this Hugging Face model "
                "in the RunPod endpoint Model setting and wait for endpoint "
                "initialization to finish before submitting a generation job. "
                "The worker will not download model weights during a paid job."
            )
        print(f"Using cached Wan model snapshot: {snapshot}", flush=True)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        PIPE = WanPipeline.from_pretrained(
            str(snapshot), torch_dtype=dtype, local_files_only=True
        )
        PIPE.to("cuda")
        PIPE.set_progress_bar_config(disable=True)
    return PIPE


def _style_suffix(profile: dict) -> str:
    """Translate broad analyzed-reference traits into prompt cues."""
    look = profile.get("look_profile") or {}
    notes = []
    saturation = look.get("average_saturation")
    if saturation is not None:
        notes.append("muted natural color palette" if float(saturation) < 42 else
                     "rich but controlled color palette" if float(saturation) > 62 else
                     "balanced natural color palette")
    luma = look.get("average_luma")
    if luma is not None:
        notes.append("bright soft documentary lighting" if float(luma) > 150 else
                     "moody cinematic lighting with visible shadow detail" if float(luma) < 95 else
                     "balanced cinematic exposure")
    motions = profile.get("camera_motion_shares") or {}
    preferred = sorted(motions.items(), key=lambda item: float(item[1]), reverse=True)
    if preferred and float(preferred[0][1]) >= 0.35:
        notes.append({"zoom_in": "slow deliberate camera push-in", "zoom_out": "gentle camera pull-back",
                      "pan_left": "smooth leftward camera pan", "pan_right": "smooth rightward camera pan",
                      "pan_up": "gentle upward camera tilt", "pan_down": "gentle downward camera tilt",
                      "static": "stable documentary camera"}.get(preferred[0][0], "stable documentary camera"))
    return "; ".join(notes)


def handler(event: dict) -> dict:
    data = event.get("input") or {}
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return {"error": "A non-empty video prompt is required."}
    seconds = max(3.0, min(5.0, float(data.get("duration_seconds", 5))))
    # Wan's latent temporal dimension uses 4n+1 frames at 16 fps.
    frames = min(81, max(49, int(math.ceil(seconds * 16 / 4)) * 4 + 1))
    width, height = int(data.get("width", 1920)), int(data.get("height", 1080))
    if width == height:
        out_w, out_h = 480, 480
    elif width > height:
        out_w, out_h = 832, 480
    else:
        out_w, out_h = 480, 832
    style = _style_suffix(data.get("style_profile") or {})
    styled_prompt = prompt if not style else f"{prompt}. Visual treatment: {style}. Original documentary footage."
    seed = int(data.get("seed", 1)) % (2**31 - 1)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pipe = load_pipeline()
    with torch.inference_mode():
        result = pipe(prompt=styled_prompt, height=out_h, width=out_w, num_frames=frames,
                      num_inference_steps=20, guidance_scale=5.0, generator=generator)
    with tempfile.TemporaryDirectory(prefix="ycore_wan_") as temp_dir:
        raw_path = Path(temp_dir) / "raw.mp4"
        final_path = Path(temp_dir) / "scene.mp4"
        export_to_video(result.frames[0], str(raw_path), fps=16)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(raw_path), "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_path)],
                       check=True, timeout=240)
        encoded = base64.b64encode(final_path.read_bytes()).decode("ascii")
    return {"video_base64": encoded, "duration_seconds": round(frames / 16, 3),
            "width": out_w, "height": out_h, "model": MODEL_ID}


runpod.serverless.start({"handler": handler})
