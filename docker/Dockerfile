FROM python:3.12-slim

WORKDIR /app

# Copy project
COPY . /app

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install .

ENV PYTHONPATH=/app

CMD ["bash"]
