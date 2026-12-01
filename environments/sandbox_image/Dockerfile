FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install --no-install-recommends -y coreutils findutils \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin sandbox \
    && mkdir -p /workspace /opt/sandbox \
    && touch /workspace/.volume-init \
    && chown -R 10001:10001 /workspace /opt/sandbox

COPY sandbox_paths.py sandbox_fs.py sandbox_runner.py sandbox_init.py /opt/sandbox/
RUN chmod 0555 /opt/sandbox/sandbox_paths.py /opt/sandbox/sandbox_fs.py /opt/sandbox/sandbox_runner.py /opt/sandbox/sandbox_init.py

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
WORKDIR /workspace
CMD ["sleep", "infinity"]
