FROM python:3.12-slim

WORKDIR /app

RUN apt-get update
#ffmpeg libgl1 libsm6 libxext6 libxrender-dev

RUN pip install --upgrade pip # upgrade pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "-m", "bash"]