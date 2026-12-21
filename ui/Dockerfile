FROM python:3.14-slim
WORKDIR /app
RUN pip install --no-cache-dir streamlit requests
COPY app_ui.py .
CMD ["streamlit", "run", "app_ui.py", "--server.address=0.0.0.0", "--server.port=8501"]