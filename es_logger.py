"""Send MLflow run info (params, metrics, status) to Elasticsearch."""
import os
from datetime import datetime, timezone

from mlflow.tracking import MlflowClient

ES_URL = os.getenv("ES_URL", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "mlflow-metrics")


def send_run_to_es(run_id, stage="run"):
    """Index one document describing an MLflow run (never stops the pipeline)."""
    try:
        from elasticsearch import Elasticsearch

        client = MlflowClient()
        run = client.get_run(run_id)
        info = run.info
        experiment = client.get_experiment(info.experiment_id)

        now = datetime.now(timezone.utc)
        end_ms = info.end_time or int(now.timestamp() * 1000)
        metrics = dict(run.data.metrics)
        params = dict(run.data.params)

        doc = {
            "@timestamp": now.isoformat(),
            "stage": stage,
            "run_id": info.run_id,
            "run_name": info.run_name,
            "experiment_id": info.experiment_id,
            "experiment_name": experiment.name,
            "model_name": params.get("model_name"),
            "status": info.status,
            "duration_seconds": round((end_ms - info.start_time) / 1000, 2),
            "params": params,
            "metrics": metrics,
        }
        for key, value in metrics.items():
            doc[f"metric_{key}"] = value
        for key in ("n_estimators", "max_depth"):
            if key in params:
                doc[f"param_{key}"] = params[key]

        Elasticsearch(ES_URL).index(index=ES_INDEX, document=doc)
        print(f"[ES] '{stage}' sent to {ES_INDEX}")
    except Exception as exc:
        print(f"[ES] WARNING: could not send to Elasticsearch: {exc}")
