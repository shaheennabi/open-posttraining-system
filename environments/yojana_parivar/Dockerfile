FROM python:3.12-slim-bookworm

RUN groupadd --gid 10001 portal \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin portal \
    && mkdir -p /opt/portal/environments/yojana_parivar /opt/portal/configs \
    && chown -R 10001:10001 /opt/portal
COPY environments/yojana_parivar /opt/portal/environments/yojana_parivar
COPY configs/yojana_parivar.json /opt/portal/configs/yojana_parivar.json
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/portal
USER 10001:10001
WORKDIR /opt/portal
EXPOSE 8080
CMD ["python", "-B", "-m", "environments.yojana_parivar.web_app"]
