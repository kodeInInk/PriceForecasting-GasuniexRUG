FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    cron \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# copy project so it can run bootstrap/training
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY deployment/ ./deployment/
COPY download-scripts/ ./download-scripts/

RUN pip install --upgrade pip && pip install .

# cron config
COPY deployment/scheduler/crontab /etc/cron.d/gasunie-cron
RUN chmod 0644 /etc/cron.d/gasunie-cron && crontab /etc/cron.d/gasunie-cron

# logs
RUN mkdir -p /var/log/cron

CMD ["cron", "-f"]
