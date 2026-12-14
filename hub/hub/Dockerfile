FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY . /hub/hub
WORKDIR /hub
CMD ["python", "hub/hub.py"]
