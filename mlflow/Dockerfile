# From the Experiment Tracking lab. The official MLflow image has no Postgres
# driver: without one, the server fails at startup with a postgresql:// store.
# Keep this tag equal to the mlflow version in uv.lock (here 3.18).
FROM ghcr.io/mlflow/mlflow:v3.18.0
RUN pip install --no-cache-dir "psycopg[binary]"