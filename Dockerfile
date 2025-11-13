FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Instalar dependencias
RUN apt update && apt install -y python3-pip git libgl1 libglib2.0-0

# Instalar dependencias de Python
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /app
COPY ./app /app

EXPOSE 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]