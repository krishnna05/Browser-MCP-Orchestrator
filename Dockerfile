FROM node:24-bookworm-slim AS node
FROM python:3.13-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PLAYWRIGHT_BROWSERS_PATH=/opt/browsers NODE_OPTIONS=--max-old-space-size=110
WORKDIR /app
COPY package.json package-lock.json ./
RUN node /usr/local/lib/node_modules/npm/bin/npm-cli.js ci --ignore-scripts --no-audit --no-fund \
 && node node_modules/playwright/cli.js install --with-deps --only-shell chromium \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt beautifulsoup4==4.14.3
COPY api ./api
COPY orchestration ./orchestration
COPY storage ./storage
COPY static ./static
COPY benchmarks ./benchmarks
COPY mcp_agent.config.yaml hosted.py public_capture.py capture.ts ./
RUN useradd -m -u 10001 runner && chown runner /app /app/benchmarks
USER runner
RUN python -m benchmarks.cli run --mode offline --profile adaptive_parallel --limit 10 --split development
CMD ["sh", "-c", "exec python -m uvicorn hosted:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --no-access-log --no-proxy-headers"]
