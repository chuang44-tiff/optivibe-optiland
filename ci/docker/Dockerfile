# PySide6 for arm64 Linux needs glibc 2.39: Ubuntu 24.04 or newer
FROM ubuntu:24.04
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates python3 python3-venv xvfb xauth procps \
 libegl1 libgl1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
 libxcb-shm0 libxcb-xinerama0 libxcb-xinput0 libxcb-shape0 libxcb-xfixes0 libdbus-1-3 libxkbcommon-x11-0 \
 libfontconfig1 libglib2.0-0t64 libxrender1 libxext6 libsm6 fonts-dejavu-core fonts-liberation && rm -rf /var/lib/apt/lists/*
RUN useradd -m ci && mkdir /work && chown ci /work
USER ci
WORKDIR /work
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/home/ci/venv
COPY --chown=ci pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --extra gui --group dev --no-install-project
