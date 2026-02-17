# Technology Stack Reference

## Overview

Comprehensive reference of technologies used across all MLOps projects.

## Cloud Platforms

### AWS
- **EC2**: Virtual servers for compute
- **S3**: Object storage for models and data
- **Lambda**: Serverless compute
- **SageMaker**: Managed ML platform
- **EKS**: Managed Kubernetes
- **RDS**: Managed databases
- **ElastiCache**: In-memory caching
- **CloudWatch**: Monitoring and logging

### Azure
- **Azure ML**: Managed ML platform
- **AKS**: Azure Kubernetes Service
- **Blob Storage**: Object storage
- **Azure Monitor**: Monitoring
- **API Management**: API gateway

### GCP
- **Vertex AI**: Managed ML platform
- **GKE**: Google Kubernetes Engine
- **Cloud Storage**: Object storage
- **Cloud Monitoring**: Observability
- **Cloud Endpoints**: API management

## Container & Orchestration

### Docker
- Container runtime
- Image building
- Multi-stage builds
- Docker Compose for local dev

### Kubernetes
- Container orchestration
- Auto-scaling
- Service discovery
- Rolling updates
- StatefulSets for stateful apps

### Helm
- Kubernetes package manager
- Chart templating
- Release management

## ML Frameworks

### TensorFlow
- Deep learning framework
- TensorFlow Serving for deployment
- TensorFlow Extended (TFX) for pipelines

### PyTorch
- Deep learning framework
- TorchServe for serving
- PyTorch Lightning for training

### Scikit-learn
- Traditional ML algorithms
- Model serialization with joblib/pickle
- Pipeline support

## MLOps Tools

### MLflow
- Experiment tracking
- Model registry
- Model deployment
- Project packaging

### Kubeflow
- ML workflows on Kubernetes
- Pipelines
- Katib for hyperparameter tuning
- KFServing for model serving

### DVC (Data Version Control)
- Data versioning
- Pipeline management
- Experiment tracking
- Remote storage support

### Feast
- Feature store
- Online and offline serving
- Feature versioning
- Time-travel queries

## CI/CD

### Jenkins
- Automation server
- Pipeline as code
- Plugin ecosystem
- Distributed builds

### GitLab CI
- Built-in CI/CD
- Container registry
- Auto DevOps
- Security scanning

### GitHub Actions
- Workflow automation
- Matrix builds
- Marketplace actions
- Self-hosted runners

### ArgoCD
- GitOps continuous delivery
- Declarative deployments
- Automated sync
- Rollback capabilities

## Monitoring & Observability

### Prometheus
- Metrics collection
- Time-series database
- PromQL query language
- Alerting rules

### Grafana
- Visualization
- Dashboards
- Alerting
- Multiple data sources

### ELK Stack
- Elasticsearch: Search and analytics
- Logstash: Log processing
- Kibana: Visualization

### Datadog
- Full-stack observability
- APM
- Log management
- Infrastructure monitoring

## Data Processing

### Apache Spark
- Distributed processing
- MLlib for ML
- Structured streaming
- DataFrames API

### Apache Airflow
- Workflow orchestration
- DAG-based pipelines
- Extensive operators
- Web UI

### Apache Kafka
- Event streaming
- Message queue
- Real-time processing
- High throughput

### Prefect
- Modern workflow orchestration
- Python-native
- Hybrid execution
- Cloud platform

## Data Quality

### Great Expectations
- Data validation
- Profiling
- Documentation generation
- Integration with pipelines

### Evidently AI
- ML monitoring
- Drift detection
- Data quality
- Model performance

## Infrastructure as Code

### Terraform
- Multi-cloud provisioning
- State management
- Module system
- Plan and apply workflow

### CloudFormation
- AWS-native IaC
- Stack management
- Change sets
- Drift detection

### Pulumi
- Modern IaC
- Multiple languages
- Cloud-native
- State management

## Service Mesh

### Istio
- Traffic management
- Security
- Observability
- Policy enforcement

### Linkerd
- Lightweight service mesh
- Automatic mTLS
- Traffic splitting
- Observability

## Databases

### PostgreSQL
- Relational database
- JSONB support
- Full-text search
- Extensions

### MongoDB
- Document database
- Flexible schema
- Aggregation pipeline
- Sharding

### Redis
- In-memory data store
- Caching
- Pub/sub
- Data structures

## Testing

### pytest
- Python testing framework
- Fixtures
- Parametrization
- Plugin ecosystem

### unittest
- Built-in Python testing
- Test discovery
- Mocking support

### Locust
- Load testing
- Python-based
- Distributed testing
- Web UI

## Security

### Vault
- Secrets management
- Dynamic secrets
- Encryption as a service
- Access control

### OAuth2/OIDC
- Authentication
- Authorization
- Token-based
- Standard protocol

### Trivy
- Container scanning
- Vulnerability detection
- IaC scanning
- SBOM generation

## Version Control

### Git
- Distributed VCS
- Branching
- Merging
- History tracking

### GitHub
- Code hosting
- Pull requests
- Actions
- Packages

### GitLab
- Complete DevOps platform
- Built-in CI/CD
- Container registry
- Security scanning

## Learning Resources

### Documentation
- Official docs for each tool
- GitHub repositories
- Community forums
- Stack Overflow

### Courses
- Coursera MLOps specialization
- Udacity ML DevOps Engineer
- AWS/Azure/GCP certifications
- Linux Foundation courses

### Books
- "Building Machine Learning Pipelines"
- "Designing Data-Intensive Applications"
- "Kubernetes in Action"
- "Site Reliability Engineering"

### Communities
- MLOps Community Slack
- Kubernetes Slack
- Reddit r/mlops
- Twitter #MLOps
