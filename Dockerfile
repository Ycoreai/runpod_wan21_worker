FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/workspace/huggingface \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/ycore-wan-worker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Reapply the CUDA-matched torchvision pin after dependency installation, then
# check its compiled NMS op and the imports that previously crashed the worker.
RUN python -m pip install --no-cache-dir --force-reinstall --no-deps \
      --index-url https://download.pytorch.org/whl/cu124 torchvision==0.20.1 && \
    python -c "import torch, torchvision; assert torch.__version__.startswith('2.5.1'), torch.__version__; from torchvision.ops import nms; nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([1.]),0.5); from transformers import AutoImageProcessor; from diffusers import DiffusionPipeline; print('worker imports OK',torch.__version__,torchvision.__version__,AutoImageProcessor.__name__,DiffusionPipeline.__name__)"
COPY handler.py .

CMD ["python", "-u", "handler.py"]
