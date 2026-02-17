# Project 9: ML Data Pipeline with Quality Gates

## Overview

Build robust data pipelines with automated quality checks, data validation, and recovery mechanisms for ML workflows using Airflow and Great Expectations.

## Architecture

```mermaid
graph TB
    subgraph "Data Sources"
        A[Databases] --> B[Data Ingestion]
        C[APIs] --> B
        D[Files] --> B
    end
    
    subgraph "Data Pipeline"
        B --> E[Data Validation]
        E --> F{Quality Check}
        F -->|Pass| G[Data Transformation]
        F -->|Fail| H[Alert & Quarantine]
        G --> I[Feature Engineering]
        I --> J[Data Quality Gates]
    end
    
    subgraph "Quality Gates"
        J --> K[Schema Validation]
        J --> L[Statistical Tests]
        J --> M[Business Rules]
        K --> N{All Pass?}
        L --> N
        M --> N
    end
    
    subgraph "Storage"
        N -->|Yes| O[Feature Store]
        N -->|No| H
        O --> P[Training Data]
        O --> Q[Serving Data]
    end
    
    subgraph "Monitoring"
        E --> R[Data Quality Dashboard]
        J --> R
        R --> S[Alerts]
    end
    
    subgraph "Recovery"
        H --> T[Error Analysis]
        T --> U[Auto-Retry]
        U --> V[Manual Review]
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | Apache Airflow |
| Validation | Great Expectations |
| Processing | Apache Spark, Pandas |
| Storage | S3, Snowflake |
| Monitoring | Prometheus, Grafana |
| Messaging | Apache Kafka |

## Data Pipeline Implementation

```python
# data_pipeline.py
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.email import EmailOperator
from datetime import datetime, timedelta
import great_expectations as ge
import pandas as pd

default_args = {
    'owner': 'data-engineering',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 3,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'ml_data_pipeline',
    default_args=default_args,
    description='ML data pipeline with quality gates',
    schedule_interval='@hourly',
    catchup=False,
    max_active_runs=1
)

def extract_data(**context):
    """Extract data from sources"""
    import psycopg2
    
    conn = psycopg2.connect(
        host="db-host",
        database="production",
        user="reader",
        password="password"
    )
    
    query = """
        SELECT * FROM transactions
        WHERE created_at >= NOW() - INTERVAL '1 hour'
    """
    
    df = pd.read_sql(query, conn)
    
    # Save to staging
    df.to_parquet('/tmp/staging/transactions.parquet')
    
    return len(df)

def validate_raw_data(**context):
    """Validate raw data quality"""
    df = pd.read_parquet('/tmp/staging/transactions.parquet')
    
    # Create Great Expectations dataset
    ge_df = ge.from_pandas(df)
    
    # Define expectations
    expectations = [
        ge_df.expect_table_row_count_to_be_between(min_value=1, max_value=1000000),
        ge_df.expect_column_values_to_not_be_null('transaction_id'),
        ge_df.expect_column_values_to_be_unique('transaction_id'),
        ge_df.expect_column_values_to_be_between('amount', min_value=0, max_value=1000000),
        ge_df.expect_column_values_to_be_in_set('status', ['completed', 'pending', 'failed']),
        ge_df.expect_column_values_to_match_regex('email', r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$')
    ]
    
    # Validate
    results = ge_df.validate()
    
    if results['success']:
        return 'transform_data'
    else:
        # Log failures
        failed_expectations = [
            exp for exp in results['results'] 
            if not exp['success']
        ]
        context['task_instance'].xcom_push(
            key='validation_failures',
            value=failed_expectations
        )
        return 'quarantine_data'

def transform_data(**context):
    """Transform and clean data"""
    df = pd.read_parquet('/tmp/staging/transactions.parquet')
    
    # Data transformations
    df['transaction_date'] = pd.to_datetime(df['created_at']).dt.date
    df['transaction_hour'] = pd.to_datetime(df['created_at']).dt.hour
    df['amount_log'] = np.log1p(df['amount'])
    
    # Handle missing values
    df['merchant_category'].fillna('UNKNOWN', inplace=True)
    
    # Remove duplicates
    df.drop_duplicates(subset=['transaction_id'], inplace=True)
    
    # Save transformed data
    df.to_parquet('/tmp/transformed/transactions.parquet')
    
    return len(df)

def engineer_features(**context):
    """Engineer ML features"""
    df = pd.read_parquet('/tmp/transformed/transactions.parquet')
    
    # Aggregate features
    user_features = df.groupby('user_id').agg({
        'amount': ['mean', 'std', 'sum', 'count'],
        'transaction_id': 'count'
    }).reset_index()
    
    user_features.columns = [
        'user_id',
        'avg_transaction_amount',
        'std_transaction_amount',
        'total_transaction_amount',
        'transaction_count',
        'transaction_frequency'
    ]
    
    # Time-based features
    df['day_of_week'] = pd.to_datetime(df['created_at']).dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Save features
    user_features.to_parquet('/tmp/features/user_features.parquet')
    
    return len(user_features)

def validate_features(**context):
    """Validate feature quality"""
    df = pd.read_parquet('/tmp/features/user_features.parquet')
    
    ge_df = ge.from_pandas(df)
    
    # Feature-specific expectations
    expectations = [
        ge_df.expect_column_values_to_not_be_null('user_id'),
        ge_df.expect_column_values_to_be_between('avg_transaction_amount', min_value=0),
        ge_df.expect_column_values_to_be_between('transaction_count', min_value=1),
        ge_df.expect_column_mean_to_be_between('avg_transaction_amount', min_value=0, max_value=10000),
        ge_df.expect_column_stdev_to_be_between('std_transaction_amount', min_value=0)
    ]
    
    results = ge_df.validate()
    
    if results['success']:
        return 'load_to_feature_store'
    else:
        return 'quarantine_features'

def load_to_feature_store(**context):
    """Load features to feature store"""
    df = pd.read_parquet('/tmp/features/user_features.parquet')
    
    # Load to Feast feature store
    from feast import FeatureStore
    fs = FeatureStore(repo_path=".")
    
    # Add timestamp
    df['event_timestamp'] = datetime.now()
    
    # Write to offline store
    df.to_parquet('s3://feature-store/user_features.parquet')
    
    # Materialize to online store
    fs.materialize_incremental(end_date=datetime.now())
    
    return len(df)

def quarantine_data(**context):
    """Quarantine failed data"""
    df = pd.read_parquet('/tmp/staging/transactions.parquet')
    failures = context['task_instance'].xcom_pull(
        task_ids='validate_raw_data',
        key='validation_failures'
    )
    
    # Save to quarantine
    quarantine_path = f'/tmp/quarantine/{datetime.now().isoformat()}.parquet'
    df.to_parquet(quarantine_path)
    
    # Log failures
    with open(f'{quarantine_path}.log', 'w') as f:
        f.write(str(failures))

# Define tasks
extract = PythonOperator(
    task_id='extract_data',
    python_callable=extract_data,
    dag=dag
)

validate_raw = BranchPythonOperator(
    task_id='validate_raw_data',
    python_callable=validate_raw_data,
    dag=dag
)

transform = PythonOperator(
    task_id='transform_data',
    python_callable=transform_data,
    dag=dag
)

feature_eng = PythonOperator(
    task_id='engineer_features',
    python_callable=engineer_features,
    dag=dag
)

validate_feat = BranchPythonOperator(
    task_id='validate_features',
    python_callable=validate_features,
    dag=dag
)

load_features = PythonOperator(
    task_id='load_to_feature_store',
    python_callable=load_to_feature_store,
    dag=dag
)

quarantine = PythonOperator(
    task_id='quarantine_data',
    python_callable=quarantine_data,
    dag=dag
)

alert = EmailOperator(
    task_id='send_alert',
    to='data-team@example.com',
    subject='Data Quality Issue',
    html_content='Data failed quality checks and was quarantined',
    dag=dag
)

# Define dependencies
extract >> validate_raw
validate_raw >> transform
validate_raw >> quarantine >> alert
transform >> feature_eng >> validate_feat
validate_feat >> load_features
validate_feat >> quarantine >> alert
```

## Data Quality Monitoring

```python
# data_quality_monitor.py
from great_expectations.data_context import DataContext
from prometheus_client import Gauge, Counter
import pandas as pd

# Prometheus metrics
data_quality_score = Gauge('data_quality_score', 'Overall data quality score')
validation_failures = Counter('validation_failures_total', 'Total validation failures', ['expectation'])
data_freshness = Gauge('data_freshness_hours', 'Hours since last data update')

class DataQualityMonitor:
    def __init__(self):
        self.context = DataContext()
    
    def run_validation_suite(self, df: pd.DataFrame, suite_name: str):
        """Run validation suite and track metrics"""
        batch = self.context.get_batch(
            {"dataset": df, "datasource": "pandas"},
            suite_name
        )
        
        results = batch.validate()
        
        # Calculate quality score
        total_expectations = len(results['results'])
        passed_expectations = sum(
            1 for r in results['results'] if r['success']
        )
        quality_score = passed_expectations / total_expectations
        
        # Update metrics
        data_quality_score.set(quality_score)
        
        # Track failures
        for result in results['results']:
            if not result['success']:
                expectation_type = result['expectation_config']['expectation_type']
                validation_failures.labels(expectation=expectation_type).inc()
        
        return results
    
    def generate_data_docs(self):
        """Generate data quality documentation"""
        self.context.build_data_docs()
    
    def check_data_freshness(self, table_name: str):
        """Check data freshness"""
        # Query last update time
        last_update = self._get_last_update_time(table_name)
        hours_old = (datetime.now() - last_update).total_seconds() / 3600
        
        data_freshness.set(hours_old)
        
        if hours_old > 24:
            self._send_freshness_alert(table_name, hours_old)
```

## Data Lineage Tracking

```python
# data_lineage.py
from dataclasses import dataclass
from typing import List, Dict
from datetime import datetime

@dataclass
class DataLineage:
    dataset_name: str
    version: str
    source_datasets: List[str]
    transformations: List[str]
    created_at: datetime
    created_by: str
    row_count: int
    schema: Dict
    
class LineageTracker:
    def __init__(self):
        self.lineage_db = {}
    
    def track_dataset(self, lineage: DataLineage):
        """Track dataset lineage"""
        key = f"{lineage.dataset_name}:{lineage.version}"
        self.lineage_db[key] = lineage
        
        # Store in database
        self._persist_lineage(lineage)
    
    def get_upstream_datasets(self, dataset_name: str):
        """Get all upstream datasets"""
        upstream = []
        for key, lineage in self.lineage_db.items():
            if dataset_name in lineage.source_datasets:
                upstream.append(lineage)
        return upstream
    
    def get_downstream_datasets(self, dataset_name: str):
        """Get all downstream datasets"""
        downstream = []
        for key, lineage in self.lineage_db.items():
            if dataset_name in lineage.source_datasets:
                downstream.append(lineage.dataset_name)
        return downstream
    
    def visualize_lineage(self, dataset_name: str):
        """Generate lineage visualization"""
        # Create graph visualization
        pass
```

## Error Recovery

```python
# error_recovery.py
from airflow.models import DagRun
from airflow.utils.state import State

class ErrorRecovery:
    def __init__(self, dag_id: str):
        self.dag_id = dag_id
    
    def analyze_failure(self, task_id: str, execution_date):
        """Analyze task failure"""
        # Get task logs
        logs = self._get_task_logs(task_id, execution_date)
        
        # Classify error
        error_type = self._classify_error(logs)
        
        # Determine recovery action
        if error_type == 'transient':
            return 'retry'
        elif error_type == 'data_quality':
            return 'quarantine'
        elif error_type == 'schema_change':
            return 'alert_team'
        else:
            return 'manual_review'
    
    def auto_retry_with_backoff(self, task_id: str, max_retries=3):
        """Retry with exponential backoff"""
        for attempt in range(max_retries):
            try:
                self._execute_task(task_id)
                return True
            except Exception as e:
                wait_time = 2 ** attempt * 60  # Exponential backoff
                time.sleep(wait_time)
        return False
    
    def recover_from_checkpoint(self, checkpoint_id: str):
        """Recover pipeline from checkpoint"""
        # Load checkpoint state
        state = self._load_checkpoint(checkpoint_id)
        
        # Resume from checkpoint
        self._resume_pipeline(state)
```

## Key Features

- Automated data validation
- Quality gates at each stage
- Data lineage tracking
- Error recovery mechanisms
- Real-time monitoring
- Quarantine system

## Resume Talking Points

- "Built data pipeline processing 10M+ records daily with 99.9% quality"
- "Implemented automated quality gates reducing bad data by 95%"
- "Created error recovery system achieving 90% auto-resolution"
- "Designed lineage tracking providing end-to-end data visibility"
