# Privacy edge (scripts/edge.py) on a Jetson Thor (JetPack 7 / L4T r39). Build on the Thor from this repo's root:
#   docker build -f deploy/thor.Dockerfile -t retina-observe .
# Run next to roadside/'s reflex (host network: the relay on 127.0.0.1:8554, the hub PC by its tailnet name; the
# panel stays on the Thor's 127.0.0.1:8092). lanes/ is mounted, so a new calibration needs a new lanes/ file and a restart:
#   docker run -d --name retina-observe --restart unless-stopped --runtime nvidia --network host \
#     -v $PWD/lanes:/app/lanes:ro -v retina-observe-hf:/root/.cache/huggingface retina-observe \
#     --src rtsp://127.0.0.1:8554/cam1 --cam 9001 --model dfine_x --to-url http://<hub>.<tailnet>.ts.net:8093/observations \
#     --rate 5 --log /obs
# (the full tailnet name: after a reboot the container can start before Tailscale's DNS. --rate: observations a second,
#  0 = every frame; --log needs a writable mount, e.g. -v $PWD/data/obs:/obs. Mounting the checkout's lanes/
#  and perception/ read-only over /app/lanes and /app/perception makes an update a pull and a restart.)
# The base image brings NVIDIA's own torch, torchvision and numpy builds; the constraint file stops pip replacing them.
# (the base lists torch as `torch @ file://...`). Weights are not baked in: dfine_x is fetched from Hugging Face on the
# first start (about 250 MB, kept in the volume); an existing cache can be mounted read-only with HF_HUB_OFFLINE=1.
# Measured on the Thor 2026-12-07: detect 116-135 ms per 1280x720 frame while another job held the GPU at 98 %,
# 430 MiB; reflex stayed at 15.0 fps.
FROM nvcr.io/nvidia/pytorch:26.03-py3
RUN pip freeze | grep -iE '^(torch|torchvision|numpy)(==| @ )' > /tmp/keep.txt \
 && pip install --no-cache-dir -c /tmp/keep.txt transformers av opencv-python-headless pydantic pyyaml requests pyarrow
WORKDIR /app
COPY perception perception
COPY scripts/edge.py scripts/serve.py scripts/
COPY lanes lanes
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/edge.py"]
