# Project 7: Automated ML Experiment Tracking Infrastructure

## Overview

Build a self-hosted experiment tracking platform with distributed hyperparameter tuning, automated experiment comparison, and cost optimization for training jobs.

## Architecture

```mermaid
graph TB
    subgraph "Experiment Management"
        A[Data Scientists] -->|Submit| B[Experiment API]
        B --> C[Experiment Scheduler]
        C --> D[Resource Allocator]
    end
    
    subgraph "Distributed Training"
        D --> E[Training Cluster]
        E --> F[Worker 1]
        E --> G[Worker 2]
        E --> H[Worker N]
    end
    
    subgraph "Hyperparameter Tuning"
        I[Optuna/Ray Tune] --> F
        I --> G
        I --> H
        F --> J[Trial Results]
        G --> J
        H --> J
    end
    
    subgraph "Tracking & Storage"
        J --> K[Metrics DB]
        J --> L[Artifact Store]
        K --> M[Experiment Dashboard]
        L --> M
    end
    
    subgraph "Analysis"
        M --> N[Auto Comparison]
        N --> O[Best Model Selection]
        O --> P[Model Registry]
    end
    
    subgraph "Cost Optimization"
        E --> Q[Resource Monitor]
        Q --> R[Cost Analytics]
        R --> S[Spot Instance Manager]
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Tracking | MLflow, Weights & Biases |
| HPO | Optuna, Ray Tune |
| Distributed | Ray, Dask |
| Storage | PostgreSQL, S3 |
| Visualization | Streamlit, Plotly |
| Orchestration | Kubernetes |

## Experiment Tracking System

```python
# experiment_tracker.py
import mlflow
from mlflow.tracking import MlflowClient
import optuna
from ray import tune
from ray.tune.schedulers import ASHAScheduler
import pandas as pd

class ExperimentTracker:
    def __init__(self, tracking_uri: str):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()
    
    def create_experiment(self, name: str, tags: dict = None):
        """Create a new experiment"""
        experiment_id = mlflow.create_experiment(
            name=name,
            tags=tags or {}
        )
        return experiment_id
    
    def log_experiment(self, experiment_name: str, params: dict, 
                      metrics: dict, artifacts: dict = None):
        """Log experiment run"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run():
            # Log parameters
            mlflow.log_params(params)
            
            # Log metrics
            mlflow.log_metrics(metrics)
            
            # Log artifacts
            if artifacts:
                for name, path in artifacts.items():
                    mlflow.log_artifact(path, name)
            
            run_id = mlflow.active_run().info.run_id
            return run_id
    
    def compare_experiments(self, experiment_ids: list):
        """Compare multiple experiments"""
        all_runs = []
        
        for exp_id in experiment_ids:
            runs = self.client.search_runs(
                experiment_ids=[exp_id],
                order_by=["metrics.accuracy DESC"]
            )
            all_runs.extend(runs)
        
        # Create comparison dataframe
        comparison_df = pd.DataFrame([
            {
                'run_id': run.info.run_id,
                'experiment_id': run.info.experiment_id,
                **run.data.params,
                **run.data.metrics
            }
            for run in all_runs
        ])
        
        return comparison_df
    
    def get_best_run(self, experiment_id: str, metric: str = 'accuracy'):
        """Get best run from experiment"""
        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
            order_by=[f"metrics.{metric} DESC"],
            max_results=1
        )
        
        if runs:
            return runs[0]
        return None
```

## Distributed Hyperparameter Tuning

```python
# hyperparameter_tuning.py
import optuna
from optuna.integration import MLflowCallback
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

class HyperparameterTuner:
    def __init__(self, tracking_uri: str):
        self.tracking_uri = tracking_uri
        ray.init(ignore_reinit_error=True)
    
    def tune_with_optuna(self, objective_func, n_trials=100):
        """Distributed HPO with Optuna"""
        mlflc = MLflowCallback(
            tracking_uri=self.tracking_uri,
            metric_name="accuracy"
        )
        
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(),
            pruner=optuna.pruners.MedianPruner()
        )
        
        study.optimize(
            objective_func,
            n_trials=n_trials,
            callbacks=[mlflc],
            n_jobs=-1  # Parallel execution
        )
        
        return study.best_params, study.best_value
    
    def tune_with_ray(self, train_func, config_space, num_samples=100):
        """Distributed HPO with Ray Tune"""
        scheduler = ASHAScheduler(
            max_t=100,
            grace_period=10,
            reduction_factor=3
        )
        
        search_alg = OptunaSearch()
        
        analysis = tune.run(
            train_func,
            config=config_space,
            num_samples=num_samples,
            scheduler=scheduler,
            search_alg=search_alg,
            resources_per_trial={"cpu": 2, "gpu": 1},
            verbose=1
        )
        
        best_config = analysis.get_best_config(metric="accuracy", mode="max")
        return best_config

# Example usage
def objective(trial):
    # Define hyperparameter search space
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    n_layers = trial.suggest_int("n_layers", 1, 5)
    
    # Train model
    model = train_model(lr, batch_size, n_layers)
    accuracy = evaluate_model(model)
    
    return accuracy

tuner = HyperparameterTuner("http://mlflow:5000")
best_params, best_score = tuner.tune_with_optuna(objective, n_trials=100)
```

## Automated Experiment Comparison

```python
# experiment_comparison.py
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class ExperimentComparator:
    def __init__(self, tracker: ExperimentTracker):
        self.tracker = tracker
    
    def generate_comparison_report(self, experiment_ids: list):
        """Generate comprehensive comparison report"""
        df = self.tracker.compare_experiments(experiment_ids)
        
        report = {
            'summary': self._generate_summary(df),
            'visualizations': self._create_visualizations(df),
            'recommendations': self._generate_recommendations(df)
        }
        
        return report
    
    def _generate_summary(self, df: pd.DataFrame):
        """Generate statistical summary"""
        summary = {
            'total_runs': len(df),
            'best_accuracy': df['accuracy'].max(),
            'mean_accuracy': df['accuracy'].mean(),
            'std_accuracy': df['accuracy'].std(),
            'best_params': df.loc[df['accuracy'].idxmax()].to_dict()
        }
        return summary
    
    def _create_visualizations(self, df: pd.DataFrame):
        """Create comparison visualizations"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy Distribution', 'Learning Rate vs Accuracy',
                          'Training Time', 'Parameter Importance')
        )
        
        # Accuracy distribution
        fig.add_trace(
            go.Histogram(x=df['accuracy'], name='Accuracy'),
            row=1, col=1
        )
        
        # Learning rate vs accuracy
        fig.add_trace(
            go.Scatter(x=df['learning_rate'], y=df['accuracy'], 
                      mode='markers', name='LR vs Acc'),
            row=1, col=2
        )
        
        # Training time
        fig.add_trace(
            go.Box(y=df['training_time'], name='Training Time'),
            row=2, col=1
        )
        
        fig.update_layout(height=800, showlegend=False)
        return fig
    
    def _generate_recommendations(self, df: pd.DataFrame):
        """Generate recommendations based on results"""
        best_run = df.loc[df['accuracy'].idxmax()]
        
        recommendations = [
            f"Best learning rate: {best_run['learning_rate']:.6f}",
            f"Optimal batch size: {best_run['batch_size']}",
            f"Recommended layers: {best_run['n_layers']}",
            f"Expected accuracy: {best_run['accuracy']:.4f}"
        ]
        
        return recommendations
```

## Cost Optimization

```python
# cost_optimizer.py
import boto3
from datetime import datetime, timedelta

class CostOptimizer:
    def __init__(self):
        self.ec2 = boto3.client('ec2')
        self.ce = boto3.client('ce')
    
    def analyze_training_costs(self, days=30):
        """Analyze ML training costs"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        response = self.ce.get_cost_and_usage(
            TimePeriod={
                'Start': start_date.strftime('%Y-%m-%d'),
                'End': end_date.strftime('%Y-%m-%d')
            },
            Granularity='DAILY',
            Metrics=['UnblendedCost'],
            Filter={
                'Tags': {
                    'Key': 'Purpose',
                    'Values': ['ML-Training']
                }
            }
        )
        
        return response
    
    def recommend_spot_instances(self, instance_type: str):
        """Recommend spot instance usage"""
        response = self.ec2.describe_spot_price_history(
            InstanceTypes=[instance_type],
            ProductDescriptions=['Linux/UNIX'],
            MaxResults=100
        )
        
        prices = [float(item['SpotPrice']) for item in response['SpotPriceHistory']]
        avg_spot_price = sum(prices) / len(prices)
        
        # Get on-demand price (simplified)
        on_demand_price = self._get_on_demand_price(instance_type)
        
        savings = ((on_demand_price - avg_spot_price) / on_demand_price) * 100
        
        return {
            'instance_type': instance_type,
            'avg_spot_price': avg_spot_price,
            'on_demand_price': on_demand_price,
            'potential_savings': f"{savings:.2f}%",
            'recommendation': 'Use spot instances' if savings > 50 else 'Use on-demand'
        }
    
    def optimize_training_schedule(self, experiments: list):
        """Optimize experiment scheduling for cost"""
        # Sort by priority and estimated cost
        sorted_experiments = sorted(
            experiments,
            key=lambda x: (x['priority'], -x['estimated_cost'])
        )
        
        schedule = []
        for exp in sorted_experiments:
            optimal_time = self._find_cheapest_time_slot()
            schedule.append({
                'experiment': exp['name'],
                'scheduled_time': optimal_time,
                'estimated_cost': exp['estimated_cost']
            })
        
        return schedule
```

## Experiment Dashboard

```python
# dashboard.py
import streamlit as st
import plotly.express as px

def create_dashboard(tracker: ExperimentTracker):
    st.title("ML Experiment Tracking Dashboard")
    
    # Sidebar
    experiment_id = st.sidebar.selectbox(
        "Select Experiment",
        tracker.client.list_experiments()
    )
    
    # Main content
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Runs", get_total_runs(experiment_id))
    
    with col2:
        st.metric("Best Accuracy", get_best_accuracy(experiment_id))
    
    with col3:
        st.metric("Avg Training Time", get_avg_training_time(experiment_id))
    
    # Visualizations
    st.subheader("Experiment Results")
    df = tracker.compare_experiments([experiment_id])
    
    fig = px.scatter(df, x='learning_rate', y='accuracy', 
                    size='batch_size', color='n_layers',
                    hover_data=['run_id'])
    st.plotly_chart(fig)
    
    # Detailed results table
    st.subheader("Detailed Results")
    st.dataframe(df)
```

## Key Features

- Self-hosted experiment tracking
- Distributed hyperparameter tuning
- Automated experiment comparison
- Cost optimization
- Interactive dashboards
- Parallel execution

## Resume Talking Points

- "Built experiment tracking platform managing 10K+ experiments"
- "Implemented distributed HPO reducing tuning time by 85%"
- "Optimized training costs saving $50K annually through spot instances"
- "Created automated comparison reports accelerating model selection"
