# Project 1: End-to-End ML Pipeline with CI/CD

## Overview

Build a production-ready ML pipeline that automates model training, validation, testing, and deployment with full CI/CD integration. This project demonstrates enterprise-grade MLOps practices.

## Architecture

```mermaid
graph TB
    subgraph "Development"
        A[Data Scientists] -->|Push Code| B[Git Repository]
        B -->|Webhook| C[CI/CD Pipeline]
    end
    
    subgraph "CI/CD Pipeline"
        C -->|Trigger| D[Build Stage]
        D -->|Run Tests| E[Test Stage]
        E -->|Train Model| F[Training Stage]
        F -->|Validate| G[Validation Stage]
        G -->|Package| H[Containerization]
    end
    
    subgraph "Model Registry"
        H -->|Register| I[MLflow Registry]
        I -->|Version Control| J[Model Versions]
    end
    
    subgraph "Deployment"
        J -->|Deploy| K{Deployment Strategy}
        K -->|Blue/Green| L[Production A]
        K -->|Canary| M[Production B]
        K -->|A/B Test| N[Production C]
    end
    
    subgraph "Monitoring"
        L --> O[Prometheus]
        M --> O
        N --> O
        O --> P[Grafana Dashboard]
        P -->|Alert| Q[On-Call Team]
    end
    
    subgraph "Rollback"
        Q -->|Issues Detected| R[Automated Rollback]
        R -->|Revert| J
    end
```

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Version Control | Git, GitHub/GitLab | Code management |
| CI/CD | Jenkins, GitLab CI | Automation |
| Containerization | Docker | Packaging |
| Orchestration | Kubernetes | Deployment |
| ML Framework | TensorFlow/PyTorch | Model training |
| Model Registry | MLflow | Version control |
| Monitoring | Prometheus + Grafana | Observability |
| Testing | pytest, unittest | Quality assurance |

## Pipeline Workflow

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant Git as Git Repo
    participant CI as CI/CD System
    participant Train as Training Cluster
    participant Registry as Model Registry
    participant K8s as Kubernetes
    participant Monitor as Monitoring
    
    Dev->>Git: Push code changes
    Git->>CI: Trigger webhook
    CI->>CI: Run unit tests
    CI->>CI: Run integration tests
    CI->>Train: Start training job
    Train->>Train: Train model
    Train->>Train: Validate metrics
    Train->>Registry: Register model
    Registry->>Registry: Version & tag
    CI->>K8s: Deploy to staging
    K8s->>Monitor: Health check
    Monitor->>CI: Validation passed
    CI->>K8s: Deploy to production
    K8s->>Monitor: Start monitoring
    Monitor->>Monitor: Track metrics
```

## Implementation Steps

### Step 1: Setup Infrastructure

```bash
# Create Kubernetes cluster
terraform init
terraform apply -var-file="production.tfvars"

# Install required tools
kubectl apply -f mlflow-deployment.yaml
kubectl apply -f prometheus-stack.yaml
```

### Step 2: Configure CI/CD Pipeline

```yaml
# .gitlab-ci.yml
stages:
  - test
  - train
  - validate
  - deploy

variables:
  DOCKER_REGISTRY: registry.example.com
  MODEL_NAME: fraud-detection

test:
  stage: test
  script:
    - pip install -r requirements.txt
    - pytest tests/ --cov=src/
    - pylint src/
  coverage: '/TOTAL.*\s+(\d+%)$/'

train:
  stage: train
  script:
    - python src/train.py --config config/training.yaml
    - python src/evaluate.py --model-path models/latest
  artifacts:
    paths:
      - models/
      - metrics/
  only:
    - main

validate:
  stage: validate
  script:
    - python src/validate.py --threshold 0.85
    - python src/register_model.py --mlflow-uri $MLFLOW_URI
  dependencies:
    - train

deploy:
  stage: deploy
  script:
    - docker build -t $DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA .
    - docker push $DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA
    - kubectl set image deployment/ml-model ml-model=$DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA
  only:
    - main
  when: manual
```

### Step 3: Model Training Script

```python
# src/train.py
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import yaml

def train_model(config):
    mlflow.set_tracking_uri(config['mlflow_uri'])
    mlflow.set_experiment(config['experiment_name'])
    
    with mlflow.start_run():
        # Load data
        X_train, y_train = load_data(config['data_path'])
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=config['n_estimators'],
            max_depth=config['max_depth']
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        predictions = model.predict(X_train)
        accuracy = accuracy_score(y_train, predictions)
        f1 = f1_score(y_train, predictions, average='weighted')
        
        # Log metrics
        mlflow.log_param("n_estimators", config['n_estimators'])
        mlflow.log_param("max_depth", config['max_depth'])
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        return model

if __name__ == "__main__":
    with open('config/training.yaml', 'r') as f:
        config = yaml.safe_load(f)
    train_model(config)
```

### Step 4: Kubernetes Deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-model
  labels:
    app: ml-model
spec:
  replicas: 3
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  selector:
    matchLabels:
      app: ml-model
  template:
    metadata:
      labels:
        app: ml-model
        version: v1
    spec:
      containers:
      - name: ml-model
        image: registry.example.com/ml-model:latest
        ports:
        - containerPort: 8080
        env:
        - name: MODEL_PATH
          value: "/models/model.pkl"
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /ready
            port: 8080
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: ml-model-service
spec:
  selector:
    app: ml-model
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8080
  type: LoadBalancer
```

### Step 5: Monitoring Configuration

```yaml
# prometheus/servicemonitor.yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: ml-model-metrics
spec:
  selector:
    matchLabels:
      app: ml-model
  endpoints:
  - port: metrics
    interval: 30s
    path: /metrics
```

## Deployment Strategies

```mermaid
graph LR
    subgraph "Blue/Green Deployment"
        A[Traffic] -->|100%| B[Blue v1.0]
        C[Green v2.0] -->|Standby| D[Ready]
        D -->|Switch| E[Traffic]
        E -->|100%| C
    end
    
    subgraph "Canary Deployment"
        F[Traffic] -->|95%| G[Stable v1.0]
        F -->|5%| H[Canary v2.0]
        H -->|Monitor| I{Metrics OK?}
        I -->|Yes| J[Increase to 100%]
        I -->|No| K[Rollback]
    end
    
    subgraph "A/B Testing"
        L[Traffic] -->|50%| M[Version A]
        L -->|50%| N[Version B]
        M --> O[Collect Metrics]
        N --> O
        O --> P[Choose Winner]
    end
```

## Key Features

- **Automated Testing**: Unit, integration, and model validation tests
- **Model Versioning**: Track all model versions with MLflow
- **Rollback Capability**: Instant rollback to previous versions
- **A/B Testing**: Compare model performance in production
- **Monitoring**: Real-time metrics and alerting
- **Scalability**: Auto-scaling based on load

## Metrics to Track

```python
# src/metrics.py
from prometheus_client import Counter, Histogram, Gauge

# Request metrics
prediction_requests = Counter(
    'model_prediction_requests_total',
    'Total prediction requests'
)

prediction_latency = Histogram(
    'model_prediction_latency_seconds',
    'Prediction latency in seconds'
)

# Model metrics
model_accuracy = Gauge(
    'model_accuracy',
    'Current model accuracy'
)

model_version = Gauge(
    'model_version',
    'Current model version deployed'
)
```

## Best Practices

1. **Version Everything**: Code, data, models, and configurations
2. **Automate Testing**: Never deploy without tests passing
3. **Monitor Continuously**: Track model performance in production
4. **Plan for Rollback**: Always have a rollback strategy
5. **Document Changes**: Maintain clear documentation of model changes
6. **Security First**: Scan containers, manage secrets properly

## Resume Talking Points

- "Built end-to-end ML pipeline with automated CI/CD reducing deployment time by 80%"
- "Implemented blue/green deployment strategy with zero-downtime releases"
- "Integrated MLflow for model versioning and experiment tracking"
- "Set up Prometheus/Grafana monitoring with custom ML metrics"
- "Achieved 99.9% uptime with automated rollback mechanisms"

## Next Steps

- Add automated retraining triggers
- Implement feature flags for gradual rollouts
- Add cost optimization for training jobs
- Integrate with data quality monitoring
