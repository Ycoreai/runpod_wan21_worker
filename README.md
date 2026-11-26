# YCORE Wan 2.1 video worker

This is the separate **moving-video** backend used by YCORE Video Studio. It
uses Wan 2.1 T2V 1.3B to create original 3–5 second 480p clips. YCORE then
places each clip on its video timeline, mixes the selected narration/music,
adds titles and transitions, and exports the project at the selected size.

## Deploy

1. Build this folder as a Linux AMD64 GPU image and push it to a container
   registry that your RunPod account can access.
2. Create or update the RunPod Serverless endpoint to use that image. Select a
   GPU with at least 16 GB VRAM for practical headroom (Wan reports about
   8.19 GB for its 1.3B model; Diffusers may need more).
3. In the endpoint's **Model** setting, attach
   `https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers:<revision>`.
   RunPod's host-side model cache makes the snapshot available under
   `/runpod-volume/huggingface-cache/hub`; wait for endpoint initialization
   and model caching to finish before submitting a video job. This avoids
   downloading the roughly 29 GB model inside a billable generation request.
4. Open YCORE Video Studio → Settings and enter
   `https://api.runpod.ai/v2/<endpoint-id>` in **RunPod video endpoint**.
   Keep the existing image endpoint unchanged; the video worker has its own ID.
5. In Auto Editor, enable **AI video clips · RunPod Wan 2.1**, choose/inspect
   any reference profile, then approve GPT-4o planning and RunPod video
   generation at the app's prompts.

The handler is configured for offline model loading: if the cached snapshot is
missing, it returns a clear setup error instead of silently downloading model
weights during a paid scene job. For local container use, pre-populate
`HF_HUB_CACHE` with this model before starting the worker.

## Cost and capability

The endpoint model cache may take time to initialize before workers become
ready. Each scene generation is a paid GPU job. YCORE asks before it submits video jobs because
the price depends on the GPU and endpoint configuration; it does not assume a
fixed price. The model emits 480p moving clips; 1080p or vertical final export
is scaled and cropped by the Studio's local FFmpeg pipeline. The analyzed
reference supplies broad pacing, motion and look cues; the worker does not
copy the reference's footage, script, people, logo or exact shot sequence.

This worker is a deployable starter, not a deployed endpoint. The app will
show a clear configuration error until a real video endpoint URL is added.

## Fix for `torchvision::nms does not exist`

The worker image pins TorchVision 0.20.1 to match the PyTorch 2.5.1 / CUDA
12.4 base image and checks that the NMS operator imports during the Docker
build. After this Dockerfile change, rebuild and deploy a **new worker image**
in RunPod; restarting the old image will keep the same import error. PyTorch's
official version matrix pairs PyTorch 2.5.1 with TorchVision 0.20.1.
