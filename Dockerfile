FROM python:3.12-slim

#system dependecnies
RUN apt-get update && apt-get install -y --no-install-recommends \
    #for compiling any dependencies
    build-essential \
    #general utility
    curl \
    #hdf5 support which is needed for netcdf which is used in meteorological data
    libhdf5-dev \
    #netcdf support for meteorological data as it is used in some download scripts
    libnetcdf-dev \
 #clean up apt cache
 && rm -rf /var/lib/apt/lists/*

#create app directory
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY deployment/ ./deployment/
COPY download-scripts/ ./download-scripts/

RUN pip install --upgrade pip && pip install .

# runtime dirs
RUN mkdir -p /app/data /app/models /app/logs

ENV PYTHONPATH=/app
ENV APP_HOST=0.0.0.0
ENV APP_PORT=8090

EXPOSE 8090

CMD ["python", "-m", "uvicorn", "deployment.api.app:app", "--host", "0.0.0.0", "--port", "8090"]