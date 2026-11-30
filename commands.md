### Run the FastAPI Prediction Service
Start the API server:
uvicorn app.main:app --host 0.0.0.0 --port 8000


### Run the Frontend Predictions Dashboard
python frontend/serve.py
at http://127.0.0.1:5500/frontend/index.html

### View the MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db

### Build & Run with Docker
docker build -t mp137-api:1.0 .
docker run -p 8000:8000 mp137-api:1.0