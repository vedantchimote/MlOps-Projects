# MLOps Best Practices

## General Principles

### 1. Version Everything
- Code (Git)
- Data (DVC, Git LFS)
- Models (MLflow, model registry)
- Configurations (Git)
- Infrastructure (Terraform)
- Dependencies (requirements.txt, Pipfile)

### 2. Automate Everything
- Testing (unit, integration, e2e)
- Deployment (CI/CD pipelines)
- Monitoring (automated alerts)
- Retraining (triggered by drift)
- Documentation (auto-generated)

### 3. Monitor Continuously
- Model performance metrics
- System health metrics
- Data quality metrics
- Business metrics
- Cost metrics

## Model Development

### Experiment Tracking
```python
# Always track experiments
import mlflow

with mlflow.start_run():
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.log_artifact("model.pkl")
```

### Reproducibility
- Pin all dependencies
- Use Docker for consistent environments
- Set random seeds
- Document data versions
- Save preprocessing steps

### Code Quality
- Write unit tests for all functions
- Use type hints
- Follow PEP 8 style guide
- Document with docstrings
- Use linters (pylint, flake8)

## Data Management

### Data Validation
```python
# Validate data at every stage
import great_expectations as ge

df = ge.read_csv("data.csv")
df.expect_column_values_to_not_be_null("user_id")
df.expect_column_values_to_be_between("age", 0, 120)
```

### Data Versioning
```bash
# Version datasets
dvc add data/train.csv
git add data/train.csv.dvc
git commit -m "Add training data v1.0"
git tag -a data-v1.0 -m "Training data version 1.0"
```

### Feature Engineering
- Centralize features in feature store
- Document feature definitions
- Track feature lineage
- Monitor feature quality
- Reuse features across models

## Model Training

### Hyperparameter Tuning
- Use automated HPO (Optuna, Ray Tune)
- Define search space carefully
- Use early stopping
- Track all trials
- Document best parameters

### Model Validation
- Use proper train/val/test splits
- Cross-validation for small datasets
- Stratified sampling for imbalanced data
- Time-based splits for time series
- Monitor for overfitting

### Distributed Training
```python
# Use distributed training for large models
import torch.distributed as dist

dist.init_process_group(backend='nccl')
model = DistributedDataParallel(model)
```

## Model Deployment

### Containerization
```dockerfile
# Multi-stage builds for smaller images
FROM python:3.9-slim as builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --user -r requirements.txt

FROM python:3.9-slim
COPY --from=builder /root/.local /root/.local
COPY . .
CMD ["python", "serve.py"]
```

### Deployment Strategies
- **Blue/Green**: Zero downtime, instant rollback
- **Canary**: Gradual rollout, risk mitigation
- **A/B Testing**: Compare model versions
- **Shadow**: Test without affecting users

### Health Checks
```python
# Implement health endpoints
@app.route('/health')
def health():
    return {'status': 'healthy', 'model_loaded': model is not None}

@app.route('/ready')
def ready():
    return {'status': 'ready', 'model_version': MODEL_VERSION}
```

## Monitoring

### Model Metrics
- Accuracy, precision, recall, F1
- Latency (p50, p95, p99)
- Throughput (requests/second)
- Error rate
- Resource utilization

### Data Drift Detection
```python
# Monitor for data drift
from evidently.pipeline.column_mapping import ColumnMapping
from evidently.test_suite import TestSuite
from evidently.tests import TestNumberOfDriftedColumns

test_suite = TestSuite(tests=[
    TestNumberOfDriftedColumns()
])
test_suite.run(reference_data=ref_df, current_data=curr_df)
```

### Alerting
- Set up alerts for critical metrics
- Define clear thresholds
- Avoid alert fatigue
- Include actionable information
- Test alert channels

## Security

### Secrets Management
```python
# Never hardcode secrets
import os
from azure.keyvault.secrets import SecretClient

secret_client = SecretClient(vault_url=os.getenv("VAULT_URL"))
api_key = secret_client.get_secret("api-key").value
```

### Access Control
- Implement RBAC
- Principle of least privilege
- Audit access logs
- Rotate credentials regularly
- Use service accounts

### Container Security
```bash
# Scan containers for vulnerabilities
trivy image ml-model:latest

# Use non-root users
USER 1000:1000
```

## Cost Optimization

### Compute
- Use spot instances for training
- Auto-scale based on load
- Right-size instances
- Use serverless when appropriate
- Schedule non-critical jobs

### Storage
- Use appropriate storage tiers
- Implement lifecycle policies
- Compress data
- Delete unused artifacts
- Use caching effectively

### Monitoring Costs
```python
# Track costs per model
import boto3

ce = boto3.client('ce')
response = ce.get_cost_and_usage(
    TimePeriod={'Start': '2024-01-01', 'End': '2024-01-31'},
    Granularity='DAILY',
    Metrics=['UnblendedCost'],
    Filter={'Tags': {'Key': 'model', 'Values': ['fraud-detection']}}
)
```

## Documentation

### Code Documentation
- Write clear docstrings
- Document assumptions
- Explain complex logic
- Include examples
- Keep docs up to date

### Model Cards
```markdown
# Model Card: Fraud Detection Model

## Model Details
- Version: 1.0
- Type: Random Forest Classifier
- Framework: Scikit-learn

## Intended Use
- Detect fraudulent transactions
- Real-time scoring
- Threshold: 0.7

## Training Data
- Dataset: transactions_2024_q1
- Size: 1M samples
- Features: 50

## Performance
- Accuracy: 0.95
- Precision: 0.92
- Recall: 0.89
- F1: 0.90

## Limitations
- May not generalize to new fraud patterns
- Requires retraining quarterly
```

## Testing

### Unit Tests
```python
# Test model predictions
def test_model_prediction():
    model = load_model()
    features = np.array([[1, 2, 3, 4, 5]])
    prediction = model.predict(features)
    assert prediction.shape == (1,)
    assert 0 <= prediction[0] <= 1
```

### Integration Tests
```python
# Test API endpoints
def test_prediction_endpoint():
    response = client.post('/predict', json={'features': [1, 2, 3]})
    assert response.status_code == 200
    assert 'prediction' in response.json()
```

### Load Tests
```python
# Test under load
from locust import HttpUser, task

class ModelUser(HttpUser):
    @task
    def predict(self):
        self.client.post("/predict", json={"features": [1, 2, 3]})
```

## Disaster Recovery

### Backup Strategy
- Regular model backups
- Configuration backups
- Data backups
- Test restore procedures
- Document recovery steps

### Rollback Plan
```bash
# Quick rollback procedure
kubectl rollout undo deployment/ml-model
# or
argocd app rollback ml-model
```

## Team Collaboration

### Code Reviews
- Review all code changes
- Check for security issues
- Verify tests pass
- Ensure documentation updated
- Use pull request templates

### Communication
- Document decisions
- Share experiment results
- Regular team syncs
- Incident post-mortems
- Knowledge sharing sessions

## Continuous Improvement

### Metrics to Track
- Deployment frequency
- Lead time for changes
- Mean time to recovery
- Change failure rate
- Model performance over time

### Feedback Loops
- Monitor user feedback
- Track business metrics
- Analyze failures
- Iterate on processes
- Share learnings

## Compliance & Governance

### Model Governance
- Approval workflows
- Audit trails
- Compliance checks
- Risk assessments
- Regular reviews

### Data Privacy
- Anonymize PII
- Implement data retention policies
- Follow GDPR/CCPA requirements
- Secure data in transit and at rest
- Regular privacy audits
