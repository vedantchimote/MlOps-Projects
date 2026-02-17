# Project 6: ML Model Registry & Governance System

## Overview

Build an enterprise-grade model registry with governance workflows, compliance checks, approval processes, and complete lineage tracking from data to deployed model.

## Architecture

```mermaid
graph TB
    subgraph "Model Development"
        A[Data Scientists] -->|Train| B[Experiments]
        B -->|Register| C[Model Registry]
    end
    
    subgraph "Model Registry"
        C --> D[Model Metadata]
        C --> E[Model Artifacts]
        C --> F[Model Versions]
        D --> G[Lineage Tracking]
    end
    
    subgraph "Governance Workflow"
        F --> H{Compliance Checks}
        H -->|Pass| I[Pending Approval]
        H -->|Fail| J[Rejected]
        I --> K[Model Review]
        K -->|Approve| L[Staging]
        K -->|Reject| J
    end
    
    subgraph "Deployment"
        L --> M{Performance Test}
        M -->|Pass| N[Production]
        M -->|Fail| O[Back to Review]
    end
    
    subgraph "Monitoring"
        N --> P[Audit Logs]
        P --> Q[Compliance Reports]
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Registry | MLflow, Custom API |
| Storage | S3, MinIO |
| Database | PostgreSQL |
| Workflow | Airflow, Prefect |
| Auth | OAuth2, RBAC |
| Audit | ELK Stack |

## Model Registry Implementation

```python
# model_registry.py
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Optional
from datetime import datetime
import mlflow
from mlflow.tracking import MlflowClient

class ModelStage(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"

class ApprovalStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"

@dataclass
class ModelMetadata:
    name: str
    version: str
    framework: str
    algorithm: str
    metrics: Dict[str, float]
    hyperparameters: Dict
    training_data: str
    owner: str
    created_at: datetime
    stage: ModelStage
    approval_status: ApprovalStatus
    tags: List[str]
    
class ModelRegistry:
    def __init__(self, tracking_uri: str):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()
    
    def register_model(self, model, metadata: ModelMetadata):
        """Register a new model with metadata"""
        with mlflow.start_run():
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Log metadata
            mlflow.log_params(metadata.hyperparameters)
            mlflow.log_metrics(metadata.metrics)
            mlflow.set_tags({
                "owner": metadata.owner,
                "framework": metadata.framework,
                "algorithm": metadata.algorithm,
                "training_data": metadata.training_data,
                "stage": metadata.stage.value,
                "approval_status": metadata.approval_status.value
            })
            
            # Register model
            model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
            mv = mlflow.register_model(model_uri, metadata.name)
            
            # Trigger compliance checks
            self._run_compliance_checks(mv.name, mv.version)
            
            return mv
    
    def _run_compliance_checks(self, model_name: str, version: str):
        """Run automated compliance checks"""
        checks = [
            self._check_bias(),
            self._check_explainability(),
            self._check_data_privacy(),
            self._check_performance_threshold()
        ]
        
        all_passed = all(checks)
        
        if all_passed:
            self._update_approval_status(
                model_name, version, ApprovalStatus.PENDING
            )
        else:
            self._update_approval_status(
                model_name, version, ApprovalStatus.REJECTED
            )
            self._send_rejection_notification(model_name, version)
    
    def _check_bias(self) -> bool:
        """Check for model bias"""
        # Implement bias detection
        return True
    
    def _check_explainability(self) -> bool:
        """Check if model is explainable"""
        # Implement explainability check
        return True
    
    def _check_data_privacy(self) -> bool:
        """Check data privacy compliance"""
        # Implement privacy checks
        return True
    
    def _check_performance_threshold(self) -> bool:
        """Check if model meets performance requirements"""
        # Implement performance checks
        return True
    
    def approve_model(self, model_name: str, version: str, approver: str):
        """Approve model for deployment"""
        # Update approval status
        self.client.set_model_version_tag(
            model_name, version, "approval_status", "approved"
        )
        self.client.set_model_version_tag(
            model_name, version, "approved_by", approver
        )
        self.client.set_model_version_tag(
            model_name, version, "approved_at", str(datetime.now())
        )
        
        # Transition to staging
        self.client.transition_model_version_stage(
            model_name, version, "Staging"
        )
        
        # Log audit event
        self._log_audit_event("model_approved", {
            "model": model_name,
            "version": version,
            "approver": approver
        })
    
    def promote_to_production(self, model_name: str, version: str):
        """Promote model to production"""
        # Run final checks
        if not self._run_production_readiness_checks(model_name, version):
            raise ValueError("Model failed production readiness checks")
        
        # Transition to production
        self.client.transition_model_version_stage(
            model_name, version, "Production"
        )
        
        # Archive old production models
        self._archive_old_production_models(model_name, version)
        
        # Log audit event
        self._log_audit_event("model_promoted", {
            "model": model_name,
            "version": version
        })
    
    def get_model_lineage(self, model_name: str, version: str):
        """Get complete model lineage"""
        mv = self.client.get_model_version(model_name, version)
        run = self.client.get_run(mv.run_id)
        
        lineage = {
            "model": model_name,
            "version": version,
            "training_data": run.data.tags.get("training_data"),
            "code_version": run.data.tags.get("git_commit"),
            "parent_run": run.data.tags.get("parent_run_id"),
            "hyperparameters": run.data.params,
            "metrics": run.data.metrics,
            "created_by": run.data.tags.get("owner"),
            "created_at": datetime.fromtimestamp(run.info.start_time / 1000)
        }
        
        return lineage
```

## Approval Workflow

```python
# approval_workflow.py
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.email import EmailOperator
from datetime import datetime

def check_compliance(**context):
    model_name = context['dag_run'].conf['model_name']
    version = context['dag_run'].conf['version']
    
    # Run compliance checks
    registry = ModelRegistry(tracking_uri="http://mlflow:5000")
    passed = registry._run_compliance_checks(model_name, version)
    
    return 'request_approval' if passed else 'reject_model'

def request_approval(**context):
    # Send approval request to stakeholders
    pass

def approve_model(**context):
    model_name = context['dag_run'].conf['model_name']
    version = context['dag_run'].conf['version']
    approver = context['dag_run'].conf['approver']
    
    registry = ModelRegistry(tracking_uri="http://mlflow:5000")
    registry.approve_model(model_name, version, approver)

dag = DAG(
    'model_approval_workflow',
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False
)

compliance_check = BranchPythonOperator(
    task_id='check_compliance',
    python_callable=check_compliance,
    dag=dag
)

request_approval_task = PythonOperator(
    task_id='request_approval',
    python_callable=request_approval,
    dag=dag
)

approve_task = PythonOperator(
    task_id='approve_model',
    python_callable=approve_model,
    dag=dag
)

reject_task = EmailOperator(
    task_id='reject_model',
    to='data-science-team@example.com',
    subject='Model Rejected',
    html_content='Model failed compliance checks',
    dag=dag
)

compliance_check >> [request_approval_task, reject_task]
request_approval_task >> approve_task
```

## RBAC Implementation

```python
# rbac.py
from enum import Enum
from typing import List

class Role(Enum):
    DATA_SCIENTIST = "data_scientist"
    ML_ENGINEER = "ml_engineer"
    MODEL_APPROVER = "model_approver"
    ADMIN = "admin"

class Permission(Enum):
    REGISTER_MODEL = "register_model"
    VIEW_MODEL = "view_model"
    APPROVE_MODEL = "approve_model"
    DEPLOY_MODEL = "deploy_model"
    DELETE_MODEL = "delete_model"

ROLE_PERMISSIONS = {
    Role.DATA_SCIENTIST: [
        Permission.REGISTER_MODEL,
        Permission.VIEW_MODEL
    ],
    Role.ML_ENGINEER: [
        Permission.REGISTER_MODEL,
        Permission.VIEW_MODEL,
        Permission.DEPLOY_MODEL
    ],
    Role.MODEL_APPROVER: [
        Permission.VIEW_MODEL,
        Permission.APPROVE_MODEL
    ],
    Role.ADMIN: list(Permission)
}

class AccessControl:
    def __init__(self):
        self.user_roles = {}
    
    def assign_role(self, user: str, role: Role):
        if user not in self.user_roles:
            self.user_roles[user] = []
        self.user_roles[user].append(role)
    
    def has_permission(self, user: str, permission: Permission) -> bool:
        user_roles = self.user_roles.get(user, [])
        for role in user_roles:
            if permission in ROLE_PERMISSIONS.get(role, []):
                return True
        return False
    
    def check_permission(self, user: str, permission: Permission):
        if not self.has_permission(user, permission):
            raise PermissionError(
                f"User {user} does not have {permission.value} permission"
            )

# Usage
ac = AccessControl()
ac.assign_role("alice@example.com", Role.DATA_SCIENTIST)
ac.assign_role("bob@example.com", Role.MODEL_APPROVER)

# Check permissions
ac.check_permission("alice@example.com", Permission.REGISTER_MODEL)  # OK
ac.check_permission("alice@example.com", Permission.APPROVE_MODEL)  # Raises error
```

## Audit Logging

```python
# audit_log.py
import logging
from elasticsearch import Elasticsearch
from datetime import datetime

class AuditLogger:
    def __init__(self, es_host: str):
        self.es = Elasticsearch([es_host])
        self.index = "model-audit-logs"
    
    def log_event(self, event_type: str, details: dict, user: str):
        """Log audit event to Elasticsearch"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "user": user,
            "details": details
        }
        
        self.es.index(index=self.index, document=event)
        logging.info(f"Audit event logged: {event_type} by {user}")
    
    def get_model_history(self, model_name: str):
        """Get all events for a model"""
        query = {
            "query": {
                "match": {
                    "details.model": model_name
                }
            },
            "sort": [
                {"timestamp": {"order": "desc"}}
            ]
        }
        
        results = self.es.search(index=self.index, body=query)
        return [hit["_source"] for hit in results["hits"]["hits"]]
```

## Model Lineage Visualization

```mermaid
graph LR
    A[Raw Data v1.0] --> B[Feature Engineering]
    B --> C[Training Dataset v2.1]
    C --> D[Model Training]
    E[Hyperparameters] --> D
    F[Code v3.5] --> D
    D --> G[Model v1.0]
    G --> H[Validation]
    H --> I[Staging]
    I --> J[Production]
```

## Key Features

- Centralized model catalog
- Automated compliance checks
- Approval workflows
- RBAC and access control
- Complete lineage tracking
- Audit logging
- Version management

## Resume Talking Points

- "Built model registry managing 500+ models with full governance"
- "Implemented automated compliance checks reducing review time by 80%"
- "Designed RBAC system ensuring regulatory compliance"
- "Created audit trail providing complete model lineage"
