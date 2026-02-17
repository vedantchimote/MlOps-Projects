# Project 10: GitOps-Based ML Deployment System

## Overview

Implement declarative ML deployments using GitOps principles with ArgoCD, enabling automated canary deployments, traffic splitting, and disaster recovery.

## Architecture

```mermaid
graph TB
    subgraph "Git Repository"
        A[Model Config] --> B[Git Commit]
        C[Deployment Manifests] --> B
        D[Model Metadata] --> B
    end
    
    subgraph "GitOps Controller"
        B --> E[ArgoCD]
        E --> F[Sync Status]
        F --> G{Config Drift?}
        G -->|Yes| H[Auto Sync]
        G -->|No| I[Monitor]
    end
    
    subgraph "Kubernetes Cluster"
        H --> J[Apply Changes]
        J --> K[Canary Deployment]
        K --> L[Traffic Split]
        L --> M[10% New Version]
        L --> N[90% Old Version]
    end
    
    subgraph "Progressive Delivery"
        M --> O[Metrics Analysis]
        N --> O
        O --> P{Metrics OK?}
        P -->|Yes| Q[Increase Traffic]
        P -->|No| R[Rollback]
        Q --> S[100% New Version]
    end
    
    subgraph "Observability"
        K --> T[Prometheus]
        T --> U[Grafana]
        U --> V[Alerts]
    end
    
    subgraph "Disaster Recovery"
        R --> W[Git Revert]
        W --> E
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| GitOps | ArgoCD, Flux |
| Service Mesh | Istio, Linkerd |
| Monitoring | Prometheus, Grafana |
| Progressive Delivery | Flagger, Argo Rollouts |
| Version Control | Git, GitHub |
| CI/CD | GitHub Actions, GitLab CI |

## GitOps Repository Structure

```
ml-gitops/
├── apps/
│   ├── fraud-detection/
│   │   ├── base/
│   │   │   ├── deployment.yaml
│   │   │   ├── service.yaml
│   │   │   └── kustomization.yaml
│   │   ├── overlays/
│   │   │   ├── dev/
│   │   │   ├── staging/
│   │   │   └── production/
│   │   └── rollout.yaml
│   └── recommendation/
├── infrastructure/
│   ├── argocd/
│   ├── istio/
│   └── monitoring/
└── models/
    ├── fraud-detection-v1.yaml
    └── fraud-detection-v2.yaml
```

## Model Deployment Manifest

```yaml
# apps/fraud-detection/base/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fraud-detection
  labels:
    app: fraud-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: fraud-detection
  template:
    metadata:
      labels:
        app: fraud-detection
        version: v1
    spec:
      containers:
      - name: model-server
        image: ml-registry/fraud-detection:v1.0.0
        ports:
        - containerPort: 8080
        env:
        - name: MODEL_PATH
          value: s3://models/fraud-detection/v1.0.0
        - name: MODEL_VERSION
          value: "1.0.0"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1"
          limits:
            memory: "4Gi"
            cpu: "2"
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
  name: fraud-detection
spec:
  selector:
    app: fraud-detection
  ports:
  - port: 80
    targetPort: 8080
  type: ClusterIP
```

## ArgoCD Application

```yaml
# argocd/fraud-detection-app.yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: fraud-detection
  namespace: argocd
spec:
  project: ml-models
  source:
    repoURL: https://github.com/org/ml-gitops
    targetRevision: main
    path: apps/fraud-detection/overlays/production
  destination:
    server: https://kubernetes.default.svc
    namespace: ml-production
  syncPolicy:
    automated:
      prune: true
      selfHeal: true
      allowEmpty: false
    syncOptions:
    - CreateNamespace=true
    retry:
      limit: 5
      backoff:
        duration: 5s
        factor: 2
        maxDuration: 3m
  ignoreDifferences:
  - group: apps
    kind: Deployment
    jsonPointers:
    - /spec/replicas
```

## Canary Deployment with Argo Rollouts

```yaml
# apps/fraud-detection/rollout.yaml
apiVersion: argoproj.io/v1alpha1
kind: Rollout
metadata:
  name: fraud-detection
spec:
  replicas: 5
  strategy:
    canary:
      steps:
      - setWeight: 10
      - pause: {duration: 5m}
      - setWeight: 20
      - pause: {duration: 5m}
      - setWeight: 40
      - pause: {duration: 10m}
      - setWeight: 60
      - pause: {duration: 10m}
      - setWeight: 80
      - pause: {duration: 10m}
      canaryService: fraud-detection-canary
      stableService: fraud-detection-stable
      trafficRouting:
        istio:
          virtualService:
            name: fraud-detection
            routes:
            - primary
      analysis:
        templates:
        - templateName: success-rate
        - templateName: latency
        startingStep: 2
        args:
        - name: service-name
          value: fraud-detection
  revisionHistoryLimit: 5
  selector:
    matchLabels:
      app: fraud-detection
  template:
    metadata:
      labels:
        app: fraud-detection
    spec:
      containers:
      - name: model-server
        image: ml-registry/fraud-detection:v2.0.0
        ports:
        - containerPort: 8080
---
apiVersion: argoproj.io/v1alpha1
kind: AnalysisTemplate
metadata:
  name: success-rate
spec:
  args:
  - name: service-name
  metrics:
  - name: success-rate
    interval: 1m
    successCondition: result[0] >= 0.95
    failureLimit: 3
    provider:
      prometheus:
        address: http://prometheus:9090
        query: |
          sum(rate(
            http_requests_total{
              service="{{args.service-name}}",
              status=~"2.."
            }[5m]
          )) /
          sum(rate(
            http_requests_total{
              service="{{args.service-name}}"
            }[5m]
          ))
---
apiVersion: argoproj.io/v1alpha1
kind: AnalysisTemplate
metadata:
  name: latency
spec:
  args:
  - name: service-name
  metrics:
  - name: latency-p95
    interval: 1m
    successCondition: result[0] <= 500
    failureLimit: 3
    provider:
      prometheus:
        address: http://prometheus:9090
        query: |
          histogram_quantile(0.95,
            sum(rate(
              http_request_duration_milliseconds_bucket{
                service="{{args.service-name}}"
              }[5m]
            )) by (le)
          )
```

## Istio Traffic Management

```yaml
# apps/fraud-detection/virtualservice.yaml
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: fraud-detection
spec:
  hosts:
  - fraud-detection
  http:
  - name: primary
    match:
    - headers:
        x-canary:
          exact: "true"
    route:
    - destination:
        host: fraud-detection
        subset: canary
      weight: 100
  - name: default
    route:
    - destination:
        host: fraud-detection
        subset: stable
      weight: 90
    - destination:
        host: fraud-detection
        subset: canary
      weight: 10
---
apiVersion: networking.istio.io/v1beta1
kind: DestinationRule
metadata:
  name: fraud-detection
spec:
  host: fraud-detection
  subsets:
  - name: stable
    labels:
      version: v1
  - name: canary
    labels:
      version: v2
```

## CI/CD Pipeline

```yaml
# .github/workflows/deploy.yml
name: Deploy ML Model

on:
  push:
    branches:
      - main
    paths:
      - 'apps/fraud-detection/**'
      - 'models/**'

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Validate Kubernetes manifests
        run: |
          kubectl apply --dry-run=client -f apps/fraud-detection/
      
      - name: Validate model config
        run: |
          python scripts/validate_model_config.py
      
      - name: Run security scan
        uses: aquasecurity/trivy-action@master
        with:
          scan-type: 'config'
          scan-ref: 'apps/fraud-detection/'
  
  deploy:
    needs: validate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Setup ArgoCD CLI
        run: |
          curl -sSL -o /usr/local/bin/argocd https://github.com/argoproj/argo-cd/releases/latest/download/argocd-linux-amd64
          chmod +x /usr/local/bin/argocd
      
      - name: Sync ArgoCD application
        run: |
          argocd app sync fraud-detection --prune
          argocd app wait fraud-detection --health
      
      - name: Monitor rollout
        run: |
          kubectl argo rollouts get rollout fraud-detection -w
      
      - name: Notify deployment
        uses: 8398a7/action-slack@v3
        with:
          status: ${{ job.status }}
          text: 'Model deployment completed'
          webhook_url: ${{ secrets.SLACK_WEBHOOK }}
```

## Disaster Recovery

```python
# disaster_recovery.py
import subprocess
from datetime import datetime

class DisasterRecovery:
    def __init__(self, repo_path: str):
        self.repo_path = repo_path
    
    def create_backup(self, tag: str):
        """Create backup tag"""
        subprocess.run([
            'git', 'tag', '-a', f'backup-{tag}',
            '-m', f'Backup created at {datetime.now()}'
        ], cwd=self.repo_path)
        
        subprocess.run(['git', 'push', 'origin', f'backup-{tag}'], 
                      cwd=self.repo_path)
    
    def rollback_to_version(self, version: str):
        """Rollback to specific version"""
        # Revert to previous commit
        subprocess.run([
            'git', 'revert', '--no-commit', f'{version}..HEAD'
        ], cwd=self.repo_path)
        
        subprocess.run([
            'git', 'commit', '-m', f'Rollback to {version}'
        ], cwd=self.repo_path)
        
        subprocess.run(['git', 'push'], cwd=self.repo_path)
        
        # ArgoCD will automatically sync
        print(f"Rolled back to {version}. ArgoCD will sync automatically.")
    
    def emergency_rollback(self):
        """Emergency rollback to last known good state"""
        # Get last successful deployment
        result = subprocess.run([
            'git', 'log', '--grep=Deployment successful', '-1', '--format=%H'
        ], cwd=self.repo_path, capture_output=True, text=True)
        
        last_good_commit = result.stdout.strip()
        
        if last_good_commit:
            self.rollback_to_version(last_good_commit)
        else:
            print("No successful deployment found!")
```

## Monitoring & Observability

```yaml
# monitoring/servicemonitor.yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: fraud-detection
spec:
  selector:
    matchLabels:
      app: fraud-detection
  endpoints:
  - port: metrics
    interval: 30s
    path: /metrics
---
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: fraud-detection-alerts
spec:
  groups:
  - name: model-performance
    interval: 30s
    rules:
    - alert: HighErrorRate
      expr: |
        rate(http_requests_total{status=~"5..",service="fraud-detection"}[5m]) > 0.05
      for: 5m
      labels:
        severity: critical
      annotations:
        summary: "High error rate detected"
        description: "Error rate is {{ $value }} for fraud-detection"
    
    - alert: HighLatency
      expr: |
        histogram_quantile(0.95, 
          rate(http_request_duration_milliseconds_bucket{service="fraud-detection"}[5m])
        ) > 1000
      for: 5m
      labels:
        severity: warning
      annotations:
        summary: "High latency detected"
        description: "P95 latency is {{ $value }}ms"
    
    - alert: ModelDrift
      expr: model_drift_score{service="fraud-detection"} > 0.1
      for: 10m
      labels:
        severity: warning
      annotations:
        summary: "Model drift detected"
```

## Key Features

- Declarative deployments
- Automated sync from Git
- Canary deployments
- Progressive delivery
- Automated rollback
- Disaster recovery
- Complete audit trail

## Resume Talking Points

- "Implemented GitOps reducing deployment time by 90%"
- "Built automated canary deployment with intelligent rollback"
- "Achieved zero-downtime deployments with 99.99% success rate"
- "Created disaster recovery system with <5 minute RTO"
