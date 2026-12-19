FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 REPROLAB_HOME=/data MPLCONFIGDIR=/tmp/mpl
WORKDIR /app
COPY pyproject.toml LICENSE ./
COPY reprolab/ ./reprolab/
RUN python -m pip install --no-cache-dir ".[server]" && useradd --create-home lab && mkdir /data && chown lab /data
COPY --from=web /web/dist ./web/dist
USER lab
EXPOSE 8000
CMD ["python","-m","uvicorn","reprolab.api:create_app","--factory","--host","0.0.0.0","--port","8000"]
