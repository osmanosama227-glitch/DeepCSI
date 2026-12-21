FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
# CPU-only torch keeps the image small; the demo does not need a GPU.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt python-multipart

COPY . .

EXPOSE 8000 8501
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
