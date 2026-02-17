# Project 3: Real-Time Model Monitoring & Drift Detection

## Overview

Build a comprehensive monitoring system that tracks model performance, detects data drift, concept drift, and automatically triggers retraining pipelines when degradation is detected.

## Architecture

```mermaid
graph TB
    subgraph "Production Models"
        A[Model v1] -->|Predictions| B[Prediction Logger]
        C[Model v2] -->|Predictions| B
    end
    
    subgraph "Data Collection"
        B --> D[Feature Store]
        B --> E[Prediction Store]
        F[Ground Truth] --> G[Label Store]
    end
    
    subgraph "Drift Detection"
        D --> H[Data Drift Detector]
        E --> I[Prediction Drift]
        G --> J[Concept Drift]
        H --> K{Drift Threshold}
        I --> K
        J --> K
    end
    
    subgraph "Performance Monitoring"
        E --> L[Accuracy Tracker]
        G --> L
        L --> M[Performance Metrics]
        M --> N{Performance Drop?}
    end
    
    subgraph "Alerting & Actions"
        K -->|Drift Detected| O[Alert System]
        N -->|Yes| O
        O --> P[Slack/Email]
        O --> Q[Auto-Retrain Pipeline]
        Q --> R[New Model Version]
    end
    
    subgraph "Visualization"
        M --> S[Grafana Dashboard]
        H --> S
        I --> S
        J --> S
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Drift Detection | Evidently AI, Alibi Detect |
| Metrics Storage | Prometheus, InfluxDB |
| Visualization | Grafana |
| Alerting | Alertmanager, PagerDuty |
| Feature Store | Feast |
| Stream Processing | Apache Kafka |

## Drift Detection Types

```mermaid
graph LR
    subgraph "Data Drift"
        A[Input Features] --> B[Statistical Tests]
        B --> C[KS Test]
        B --> D[Chi-Square]
        B --> E[PSI]
    end
    
    subgraph "Concept Drift"
        F[Feature-Label Relationship] --> G[Model Performance]
        G --> H[Accuracy Drop]
        G --> I[F1 Score Drop]
    end
    
    subgraph "Prediction Drift"
        J[Output Distribution] --> K[Compare Distributions]
        K --> L[Jensen-Shannon]
        K --> M[Wasserstein Distance]
    end
```

## Implementation

### Drift Detection Service

```python
# drift_detector.py
from evidently.pipeline.column_mapping import ColumnMapping
from evidently.test_suite import TestSuite
from evidently.tests import *
import pandas as pd
from prometheus_client import Gauge, Counter
import logging

# Prometheus metrics
data_drift_score = Gauge('model_data_drift_score', 'Data drift score')
concept_drift_detected = Counter('model_concept_drift_total', 'Concept drift events')
prediction_drift_score = Gauge('model_prediction_drift_score', 'Prediction drift score')

class DriftDetector:
    def __init__(self, reference_data, threshold=0.1):
        self.reference_data = reference_data
        self.threshold = threshold
        self.logger = logging.getLogger(__name__)
        
    def detect_data_drift(self, current_data):
        """Detect drift in input features"""
        test_suite = TestSuite(tests=[
            TestNumberOfDriftedColumns(),
            TestShareOfDriftedColumns(),
            TestColumnDrift(column_name='feature_1'),
        ])
        
        test_suite.run(
            reference_data=self.reference_data,
            current_data=current_data
        )
        
        results = test_suite.as_dict()
        drift_score = results['tests'][1]['parameters']['value']
        
        # Update Prometheus metric
        data_drift_score.set(drift_score)
        
        if drift_score > self.threshold:
            self.logger.warning(f"Data drift detected: {drift_score}")
            self.trigger_alert("data_drift", drift_score)
            return True
        return False
    
    def detect_concept_drift(self, current_predictions, current_labels):
        """Detect drift in model performance"""
        from sklearn.metrics import accuracy_score, f1_score
        
        accuracy = accuracy_score(current_labels, current_predictions)
        f1 = f1_score(current_labels, current_predictions, average='weighted')
        
        # Compare with baseline
        baseline_accuracy = 0.85
        baseline_f1 = 0.83
        
        accuracy_drop = baseline_accuracy - accuracy
        f1_drop = baseline_f1 - f1
        
        if accuracy_drop > 0.05 or f1_drop > 0.05:
            concept_drift_detected.inc()
            self.logger.warning(f"Concept drift: accuracy={accuracy}, f1={f1}")
            self.trigger_alert("concept_drift", {
                "accuracy": accuracy,
                "f1": f1,
                "accuracy_drop": accuracy_drop
            })
            return True
        return False
    
    def detect_prediction_drift(self, reference_predictions, current_predictions):
        """Detect drift in prediction distribution"""
        from scipy.stats import ks_2samp
        
        statistic, pvalue = ks_2samp(reference_predictions, current_predictions)
        
        prediction_drift_score.set(statistic)
        
        if pvalue < 0.05:
            self.logger.warning(f"Prediction drift detected: p-value={pvalue}")
            self.trigger_alert("prediction_drift", statistic)
            return True
        return False
    
    def trigger_alert(self, drift_type, details):
        """Send alerts and trigger retraining"""
        # Send to Slack
        send_slack_alert(drift_type, details)
        
        # Trigger retraining pipeline
        if drift_type in ['data_drift', 'concept_drift']:
            trigger_retraining_pipeline()

def send_slack_alert(drift_type, details):
    import requests
    webhook_url = "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
    message = {
        "text": f"🚨 {drift_type.upper()} detected!",
        "attachments": [{
            "color": "danger",
            "fields": [{
                "title": "Details",
                "value": str(details),
                "short": False
            }]
        }]
    }
    requests.post(webhook_url, json=message)

def trigger_retraining_pipeline():
    import subprocess
    subprocess.run(["kubectl", "create", "job", "--from=cronjob/model-training", "retrain-job"])
```

### Monitoring Dashboard Configuration

```yaml
# grafana-dashboard.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: ml-monitoring-dashboard
data:
  dashboard.json: |
    {
      "dashboard": {
        "title": "ML Model Monitoring",
        "panels": [
          {
            "title": "Data Drift Score",
            "targets": [{
              "expr": "model_data_drift_score"
            }],
            "type": "graph"
          },
          {
            "title": "Model Accuracy",
            "targets": [{
              "expr": "model_accuracy"
            }],
            "type": "gauge",
            "thresholds": [
              {"value": 0.7, "color": "red"},
              {"value": 0.8, "color": "yellow"},
              {"value": 0.9, "color": "green"}
            ]
          },
          {
            "title": "Prediction Latency",
            "targets": [{
              "expr": "histogram_quantile(0.95, model_prediction_latency_seconds_bucket)"
            }],
            "type": "graph"
          },
          {
            "title": "Drift Events",
            "targets": [{
              "expr": "rate(model_concept_drift_total[5m])"
            }],
            "type": "stat"
          }
        ]
      }
    }
```

### Automated Retraining Pipeline

```python
# retrain_pipeline.py
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'model_retraining',
    default_args=default_args,
    description='Automated model retraining on drift detection',
    schedule_interval=None,  # Triggered manually or by drift detection
    catchup=False,
)

def fetch_new_data():
    # Fetch recent production data
    pass

def train_new_model():
    # Train model with new data
    pass

def validate_model():
    # Validate against holdout set
    pass

def deploy_if_better():
    # Deploy only if new model performs better
    pass

fetch_data = PythonOperator(
    task_id='fetch_new_data',
    python_callable=fetch_new_data,
    dag=dag,
)

train_model = PythonOperator(
    task_id='train_new_model',
    python_callable=train_new_model,
    dag=dag,
)

validate = PythonOperator(
    task_id='validate_model',
    python_callable=validate_model,
    dag=dag,
)

deploy = PythonOperator(
    task_id='deploy_if_better',
    python_callable=deploy_if_better,
    dag=dag,
)

fetch_data >> train_model >> validate >> deploy
```

## Monitoring Metrics

```mermaid
graph TB
    subgraph "Model Metrics"
        A[Accuracy]
        B[Precision]
        C[Recall]
        D[F1 Score]
        E[AUC-ROC]
    end
    
    subgraph "System Metrics"
        F[Latency]
        G[Throughput]
        H[Error Rate]
        I[CPU/Memory]
    end
    
    subgraph "Business Metrics"
        J[Prediction Volume]
        K[Cost per Prediction]
        L[Revenue Impact]
    end
```

## Key Features

- Real-time drift detection
- Automated alerting
- Self-healing retraining
- Comprehensive dashboards
- Historical trend analysis
- A/B test monitoring

## Resume Talking Points

- "Built real-time drift detection system reducing model degradation incidents by 70%"
- "Implemented automated retraining pipeline triggered by performance thresholds"
- "Created comprehensive monitoring dashboards tracking 20+ ML metrics"
- "Reduced mean time to detection (MTTD) from days to minutes"
