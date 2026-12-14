FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install --no-install-recommends -y coreutils findutils ca-certificates \
        libasound2 libatk-bridge2.0-0 libatk1.0-0 libatspi2.0-0 libcairo2 libcups2 \
        libdbus-1-3 libdrm2 libgbm1 libglib2.0-0 libnspr4 libnss3 libpango-1.0-0 \
        libx11-6 libx11-xcb1 libxcb1 libxcomposite1 libxdamage1 libxext6 libxfixes3 \
        libxkbcommon0 libxrandr2 libxshmfence1 libxtst6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin sandbox \
    && mkdir -p /workspace /opt/sandbox /opt/browser \
    && touch /workspace/.volume-init \
    && chown -R 10001:10001 /workspace /opt/sandbox /opt/browser

ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright
RUN pip install --no-cache-dir playwright==1.64.1 \
    && playwright install chromium

COPY environments/sandbox_image/sandbox_paths.py environments/sandbox_image/sandbox_fs.py \
     environments/sandbox_image/sandbox_runner.py environments/sandbox_image/sandbox_init.py /opt/sandbox/
COPY environments/browser_sandbox_image/browser_server.py environments/browser_sandbox_image/browser_client.py /opt/browser/
RUN chmod 0555 /opt/sandbox/*.py /opt/browser/*.py
COPY environments/browser_sandbox_image/bookmarks.txt /workspace/bookmarks.txt

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
WORKDIR /workspace
CMD ["sleep", "infinity"]
