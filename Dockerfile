# The RunPod endpoint currently schedules NVIDIA Blackwell PRO 6000 MIG
# workers (compute capability sm_120). PyTorch 2.5/CUDA 12.4 cannot launch
# kernels on that GPU; Blackwell support starts with PyTorch 2.7 + CUDA 12.8.
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/workspace/huggingface \
    HF_HUB_DISABLE_XET=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace/ycore-wan-worker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Reapply the CUDA-matched torchvision pin after dependency installation and
# check its compiled NMS op plus the imports that previously crashed the worker.
# RunPod builds images without attaching the target GPU, so CUDA architecture
# checks belong in the worker's runtime startup, not in this build step.
RUN python -m pip install --no-cache-dir --force-reinstall --no-deps \
      --index-url https://download.pytorch.org/whl/cu128 torchvision==0.22.0 && \
    python -c "import torch, torchvision, ftfy; assert torch.__version__.startswith('2.7.0'), torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda; from torchvision.ops import nms; nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([1.]),0.5); from transformers import AutoImageProcessor; from diffusers import WanPipeline; print('worker imports OK',torch.__version__,torchvision.__version__,torch.version.cuda,AutoImageProcessor.__name__,WanPipeline.__name__,ftfy.__version__)"
COPY handler.py .

CMD ["python", "-u", "handler.py"]
