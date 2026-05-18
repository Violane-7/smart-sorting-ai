FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["bash", "-lc", "mkdir -p models outputs/graphs data/processed && if [ ! -f models/smart_sorter_model.pkl ]; then python train_pipeline.py; fi && streamlit run app/app.py --server.port=8501 --server.address=0.0.0.0"]
