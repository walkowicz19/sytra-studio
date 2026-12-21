FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pil xvfb xdotool openbox chromium ca-certificates fonts-liberation \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 sytra \
    && mkdir -p /workspace /home/sytra/profile \
    && chown -R sytra:sytra /workspace /home/sytra
COPY desktop_control.py desktop_server.py /opt/sytra/
ENV DISPLAY=:99 SYTRA_DEDICATED_DESKTOP=1 HOME=/home/sytra
USER sytra
WORKDIR /workspace
EXPOSE 8765
CMD ["sh", "-c", "Xvfb :99 -screen 0 1280x800x24 -nolisten tcp & sleep 1; openbox >/dev/null 2>&1 & chromium --no-sandbox --disable-dev-shm-usage --no-first-run --user-data-dir=/home/sytra/profile about:blank >/dev/null 2>&1 & exec python3 /opt/sytra/desktop_server.py"]
