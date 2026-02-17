# Project 5: Feature Store with Data Versioning

## Overview

Build a centralized feature repository with versioning, time-travel capabilities, and automated feature engineering pipelines for consistent feature access across training and serving.

## Architecture

```mermaid
graph TB
    subgraph "Data Sources"
        A[Databases] --> B[Feature Engineering]
        C[Data Lakes] --> B
        D[Streaming Data] --> B
    end
    
    subgraph "Feature Store"
        B --> E[Feature Registry]
        E --> F[Online Store - Redis]
        E --> G[Offline Store - S3/Parquet]
        E --> H[Feature Metadata]
    end
    
    subgraph "Versioning"
        G --> I[DVC]
        I --> J[Git Repository]
        J --> K[Version History]
    end
    
    subgraph "Consumers"
        F -->|Low Latency| L[Model Serving]
        G -->|Batch| M[Model Training]
        H -->|Discovery| N[Data Scientists]
    end
    
    subgraph "Monitoring"
        F --> O[Feature Quality]
        G --> O
        O --> P[Data Validation]
        P --> Q[Alerts]
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Feature Store | Feast, Tecton |
| Versioning | DVC, Git |
| Online Store | Redis, DynamoDB |
| Offline Store | S3, Parquet |
| Orchestration | Airflow |
| Validation | Great Expectations |

## Feature Store Implementation

```python
# feature_store.py
from feast import FeatureStore, Entity, FeatureView, Field
from feast.types import Float32, Int64, String
from datetime import timedelta
import pandas as pd

# Define entities
user = Entity(
    name="user_id",
    description="User identifier",
    value_type=Int64
)

# Define feature view
user_features = FeatureView(
    name="user_features",
    entities=[user],
    ttl=timedelta(days=1),
    schema=[
        Field(name="age", dtype=Int64),
        Field(name="credit_score", dtype=Int64),
        Field(name="account_balance", dtype=Float32),
        Field(name="transaction_count_7d", dtype=Int64),
        Field(name="avg_transaction_amount_30d", dtype=Float32),
    ],
    online=True,
    source=ParquetDataSource(
        path="s3://feature-store/user_features.parquet",
        timestamp_field="event_timestamp"
    ),
    tags={"team": "fraud-detection", "version": "v1"}
)

# Initialize feature store
fs = FeatureStore(repo_path=".")

# Register features
fs.apply([user, user_features])

# Get online features for serving
def get_online_features(user_ids):
    feature_vector = fs.get_online_features(
        features=[
            "user_features:age",
            "user_features:credit_score",
            "user_features:transaction_count_7d"
        ],
        entity_rows=[{"user_id": uid} for uid in user_ids]
    )
    return feature_vector.to_df()

# Get historical features for training
def get_historical_features(entity_df):
    training_df = fs.get_historical_features(
        entity_df=entity_df,
        features=[
            "user_features:age",
            "user_features:credit_score",
            "user_features:transaction_count_7d"
        ]
    ).to_df()
    return training_df
```

## Feature Engineering Pipeline

```python
# feature_engineering.py
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import pandas as pd

def compute_user_features():
    """Compute user-level features"""
    # Read raw data
    transactions = pd.read_sql("SELECT * FROM transactions", conn)
    users = pd.read_sql("SELECT * FROM users", conn)
    
    # Aggregate features
    user_features = transactions.groupby('user_id').agg({
        'transaction_amount': ['mean', 'std', 'sum'],
        'transaction_id': 'count'
    }).reset_index()
    
    # Rename columns
    user_features.columns = [
        'user_id',
        'avg_transaction_amount_30d',
        'std_transaction_amount_30d',
        'total_transaction_amount_30d',
        'transaction_count_30d'
    ]
    
    # Join with user data
    features = users.merge(user_features, on='user_id')
    
    # Add timestamp
    features['event_timestamp'] = datetime.now()
    
    return features

def materialize_features(features_df):
    """Write features to offline and online stores"""
    # Write to offline store (S3/Parquet)
    features_df.to_parquet(
        's3://feature-store/user_features.parquet',
        index=False
    )
    
    # Write to online store (Redis)
    import redis
    r = redis.Redis(host='redis', port=6379)
    
    for _, row in features_df.iterrows():
        key = f"user:{row['user_id']}"
        r.hset(key, mapping=row.to_dict())
        r.expire(key, 86400)  # 24 hour TTL

def validate_features(features_df):
    """Validate feature quality"""
    from great_expectations.dataset import PandasDataset
    
    ge_df = PandasDataset(features_df)
    
    # Define expectations
    ge_df.expect_column_values_to_not_be_null('user_id')
    ge_df.expect_column_values_to_be_between('age', 18, 100)
    ge_df.expect_column_values_to_be_between('credit_score', 300, 850)
    
    results = ge_df.validate()
    
    if not results['success']:
        raise ValueError("Feature validation failed!")
    
    return results

# Airflow DAG
dag = DAG(
    'feature_engineering',
    default_args={
        'owner': 'mlops',
        'start_date': datetime(2024, 1, 1),
        'retries': 2,
    },
    schedule_interval='@hourly',
    catchup=False
)

compute = PythonOperator(
    task_id='compute_features',
    python_callable=compute_user_features,
    dag=dag
)

validate = PythonOperator(
    task_id='validate_features',
    python_callable=validate_features,
    dag=dag
)

materialize = PythonOperator(
    task_id='materialize_features',
    python_callable=materialize_features,
    dag=dag
)

compute >> validate >> materialize
```

## Data Versioning with DVC

```yaml
# .dvc/config
[core]
    remote = s3storage
    autostage = true

['remote "s3storage"']
    url = s3://ml-feature-store/dvc-storage
    region = us-east-1
```

```bash
# Version control features
dvc add data/user_features.parquet
git add data/user_features.parquet.dvc
git commit -m "Add user features v1.0"
git tag -a v1.0 -m "Feature set version 1.0"
git push origin v1.0

# Time travel to previous version
git checkout v1.0
dvc checkout
```

## Feature Registry

```python
# feature_registry.py
from dataclasses import dataclass
from typing import List, Dict
from datetime import datetime

@dataclass
class FeatureMetadata:
    name: str
    description: str
    data_type: str
    owner: str
    created_at: datetime
    version: str
    tags: List[str]
    dependencies: List[str]
    sla_hours: int
    
class FeatureRegistry:
    def __init__(self):
        self.features = {}
    
    def register_feature(self, metadata: FeatureMetadata):
        """Register a new feature"""
        self.features[metadata.name] = metadata
        
        # Store in database
        self._persist_metadata(metadata)
    
    def search_features(self, query: str, tags: List[str] = None):
        """Search features by name or tags"""
        results = []
        for name, meta in self.features.items():
            if query.lower() in name.lower():
                if tags is None or any(t in meta.tags for t in tags):
                    results.append(meta)
        return results
    
    def get_feature_lineage(self, feature_name: str):
        """Get feature dependencies and lineage"""
        feature = self.features.get(feature_name)
        if not feature:
            return None
        
        lineage = {
            'feature': feature_name,
            'dependencies': feature.dependencies,
            'downstream': self._get_downstream_features(feature_name)
        }
        return lineage
    
    def _get_downstream_features(self, feature_name: str):
        """Find features that depend on this feature"""
        downstream = []
        for name, meta in self.features.items():
            if feature_name in meta.dependencies:
                downstream.append(name)
        return downstream

# Usage
registry = FeatureRegistry()

registry.register_feature(FeatureMetadata(
    name="user_transaction_count_7d",
    description="Number of transactions in last 7 days",
    data_type="int64",
    owner="fraud-team",
    created_at=datetime.now(),
    version="1.0",
    tags=["user", "transaction", "temporal"],
    dependencies=["raw_transactions"],
    sla_hours=2
))
```

## Feature Monitoring

```mermaid
graph LR
    A[Feature Pipeline] --> B[Compute Features]
    B --> C{Quality Checks}
    C -->|Pass| D[Materialize]
    C -->|Fail| E[Alert]
    D --> F[Monitor Freshness]
    F --> G{SLA Met?}
    G -->|No| E
    G -->|Yes| H[Success]
```

```python
# feature_monitoring.py
from prometheus_client import Gauge, Counter
import time

# Metrics
feature_freshness = Gauge('feature_freshness_hours', 'Hours since last update', ['feature_name'])
feature_null_rate = Gauge('feature_null_rate', 'Percentage of null values', ['feature_name'])
feature_computation_time = Gauge('feature_computation_seconds', 'Time to compute', ['feature_name'])

def monitor_feature_freshness(feature_name, last_update):
    hours_old = (datetime.now() - last_update).total_seconds() / 3600
    feature_freshness.labels(feature_name=feature_name).set(hours_old)
    
    if hours_old > 24:
        send_alert(f"Feature {feature_name} is {hours_old} hours old!")

def monitor_feature_quality(feature_name, df):
    null_rate = df[feature_name].isnull().sum() / len(df)
    feature_null_rate.labels(feature_name=feature_name).set(null_rate)
    
    if null_rate > 0.1:
        send_alert(f"Feature {feature_name} has {null_rate*100}% null values!")
```

## Key Features

- Centralized feature repository
- Online and offline stores
- Data versioning with DVC
- Time-travel capabilities
- Feature discovery and lineage
- Automated quality monitoring

## Resume Talking Points

- "Built feature store serving 1M+ features/second with <10ms latency"
- "Implemented data versioning enabling reproducible ML experiments"
- "Reduced feature engineering time by 70% through reusability"
- "Ensured training-serving consistency eliminating skew issues"
