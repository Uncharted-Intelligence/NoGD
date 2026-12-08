FROM --platform=linux/arm64 ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      box64 \
      xvfb openbox x11-utils xdotool scrot \
      ffmpeg \
      libx11-6 libxext6 libxrender1 libxrandr2 libxcursor1 libxi6 libxfixes3 libxcomposite1 libxinerama1 \
      libfreetype6 libfontconfig1 libasound2t64 libpulse0 libglib2.0-0 libgl1 libglu1-mesa \
      python3 python3-pil python3-numpy python3-xlib \
      procps \
    && rm -rf /var/lib/apt/lists/*

ENV DISPLAY=:99
ENV BOX64_LOG=0
ENV BOX64_NOBANNER=1
ENV WINEDEBUG=-all
ENV WINEDLLOVERRIDES="mscoree,mshtml="
WORKDIR /workspace
