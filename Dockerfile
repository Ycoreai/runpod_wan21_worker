FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/workspace/huggingface \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && \
    rm -rf /var/lib/apt/lists/*

# Keep TorchVision's compiled CUDA operators aligned with the PyTorch 2.5.1
# + CUDA 12.4 runtime in the base image. A mismatched wheel can fail during
# Transformers import with "operator torchvision::nms does not exist".
RUN python -m pip install --no-cache-dir --force-reinstall --no-deps \
      --index-url https://download.pytorch.org/whl/cu124 torchvision==0.20.1 && \
    python -c "import torch, torchvision; from torchvision.ops import nms; nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([1.]),0.5); print('torch',torch.__version__,'torchvision',torchvision.__version__)"

WORKDIR /workspace/ycore-wan-worker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Fail the image build if Transformers/Diffusers cannot import the exact
# AutoImageProcessor dependency that previously caused the worker to exit.
RUN python -c "from transformers import AutoImageProcessor; from diffusers import DiffusionPipeline; print('worker imports OK', AutoImageProcessor.__name__, DiffusionPipeline.__name__)"
COPY handler.py .

CMD ["python", "-u", "handler.py"]
