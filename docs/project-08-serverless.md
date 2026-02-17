# Project 8: Serverless ML Inference Platform

## Overview

Build a cost-effective serverless ML inference platform using AWS Lambda, optimized for cold start performance, with auto-scaling and comprehensive cost analysis.

## Architecture

```mermaid
graph TB
    subgraph "API Layer"
        A[API Gateway] --> B[Lambda Authorizer]
        B --> C{Route}
    end
    
    subgraph "Inference Functions"
        C -->|Model A| D[Lambda Function A]
        C -->|Model B| E[Lambda Function B]
        C -->|Model C| F[Lambda Function C]
    end
    
    subgraph "Model Storage"
        G[S3 Bucket] -->|Load| D
        G -->|Load| E
        G -->|Load| F
    end
    
    subgraph "Caching"
        H[ElastiCache] -->|Cache Results| D
        H -->|Cache Results| E
        H -->|Cache Results| F
    end
    
    subgraph "Monitoring"
        D --> I[CloudWatch]
        E --> I
        F --> I
        I --> J[Cost Dashboard]
        I --> K[Performance Metrics]
    end
    
    subgraph "Optimization"
        L[Provisioned Concurrency] --> D
        M[Lambda Layers] --> D
        M --> E
        M --> F
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Compute | AWS Lambda |
| API | API Gateway |
| Storage | S3, EFS |
| Cache | ElastiCache Redis |
| Monitoring | CloudWatch, X-Ray |
| IaC | Serverless Framework, SAM |

## Lambda Function Implementation

```python
# lambda_handler.py
import json
import boto3
import pickle
import numpy as np
from functools import lru_cache
import redis

s3 = boto3.client('s3')
redis_client = redis.Redis(host='redis-endpoint', port=6379)

MODEL_BUCKET = 'ml-models'
MODEL_KEY = 'fraud-detector/model.pkl'

@lru_cache(maxsize=1)
def load_model():
    """Load model with caching to reduce cold starts"""
    try:
        # Try to load from /tmp (persists across warm starts)
        with open('/tmp/model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        # Download from S3
        s3.download_file(MODEL_BUCKET, MODEL_KEY, '/tmp/model.pkl')
        with open('/tmp/model.pkl', 'rb') as f:
            return pickle.load(f)

def lambda_handler(event, context):
    """Main Lambda handler"""
    try:
        # Parse request
        body = json.loads(event['body'])
        features = np.array(body['features']).reshape(1, -1)
        
        # Check cache
        cache_key = f"prediction:{hash(str(features))}"
        cached_result = redis_client.get(cache_key)
        
        if cached_result:
            return {
                'statusCode': 200,
                'body': json.dumps({
                    'prediction': json.loads(cached_result),
                    'cached': True
                })
            }
        
        # Load model and predict
        model = load_model()
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0].tolist()
        
        result = {
            'prediction': int(prediction),
            'probability': probability,
            'model_version': '1.0'
        }
        
        # Cache result
        redis_client.setex(cache_key, 3600, json.dumps(result))
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                **result,
                'cached': False
            })
        }
    
    except Exception as e:
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
```

## Serverless Framework Configuration

```yaml
# serverless.yml
service: ml-inference

provider:
  name: aws
  runtime: python3.9
  region: us-east-1
  memorySize: 3008  # Max memory for better CPU
  timeout: 30
  environment:
    MODEL_BUCKET: ${self:custom.modelBucket}
    REDIS_ENDPOINT: ${self:custom.redisEndpoint}
  
  iamRoleStatements:
    - Effect: Allow
      Action:
        - s3:GetObject
      Resource: arn:aws:s3:::${self:custom.modelBucket}/*
    - Effect: Allow
      Action:
        - elasticache:*
      Resource: "*"

functions:
  predict:
    handler: lambda_handler.lambda_handler
    events:
      - http:
          path: predict
          method: post
          cors: true
    layers:
      - ${self:custom.mlLayer}
    provisionedConcurrency: 2  # Keep 2 instances warm
    reservedConcurrency: 100   # Max concurrent executions
  
  batchPredict:
    handler: batch_handler.lambda_handler
    timeout: 900  # 15 minutes for batch
    memorySize: 10240  # 10GB
    events:
      - s3:
          bucket: ${self:custom.inputBucket}
          event: s3:ObjectCreated:*
          rules:
            - prefix: batch-input/

layers:
  mlDependencies:
    path: layers/ml-dependencies
    name: ml-dependencies
    description: ML libraries (numpy, scikit-learn)
    compatibleRuntimes:
      - python3.9

custom:
  modelBucket: ml-models-${self:provider.stage}
  inputBucket: ml-batch-input-${self:provider.stage}
  redisEndpoint: ${ssm:/ml-inference/redis-endpoint}
  mlLayer: arn:aws:lambda:us-east-1:123456789:layer:ml-dependencies:1

plugins:
  - serverless-python-requirements
  - serverless-plugin-warmup

resources:
  Resources:
    # API Gateway with caching
    ApiGatewayRestApi:
      Type: AWS::ApiGateway::RestApi
      Properties:
        Name: ${self:service}-${self:provider.stage}
    
    # ElastiCache for Redis
    RedisCluster:
      Type: AWS::ElastiCache::CacheCluster
      Properties:
        CacheNodeType: cache.t3.micro
        Engine: redis
        NumCacheNodes: 1
```

## Cold Start Optimization

```python
# cold_start_optimizer.py
import sys
import os

# Optimize imports - only import what's needed
def optimize_imports():
    """Lazy import heavy libraries"""
    global np, pd, sklearn
    import numpy as np
    import pandas as pd
    import sklearn

# Pre-compile Python files
def precompile_modules():
    """Compile .py files to .pyc for faster loading"""
    import py_compile
    import glob
    
    for py_file in glob.glob('/var/task/**/*.py', recursive=True):
        try:
            py_compile.compile(py_file, doraise=True)
        except:
            pass

# Use Lambda layers for dependencies
# Layer structure:
# python/
#   lib/
#     python3.9/
#       site-packages/
#         numpy/
#         sklearn/
#         pandas/

# Provisioned concurrency configuration
def configure_provisioned_concurrency():
    """Configure auto-scaling for provisioned concurrency"""
    import boto3
    
    client = boto3.client('application-autoscaling')
    
    # Register scalable target
    client.register_scalable_target(
        ServiceNamespace='lambda',
        ResourceId='function:ml-inference-predict:provisioned',
        ScalableDimension='lambda:function:ProvisionedConcurrencyUtilization',
        MinCapacity=2,
        MaxCapacity=100
    )
    
    # Create scaling policy
    client.put_scaling_policy(
        PolicyName='ml-inference-scaling',
        ServiceNamespace='lambda',
        ResourceId='function:ml-inference-predict:provisioned',
        ScalableDimension='lambda:function:ProvisionedConcurrencyUtilization',
        PolicyType='TargetTrackingScaling',
        TargetTrackingScalingPolicyConfiguration={
            'TargetValue': 0.70,  # 70% utilization
            'PredefinedMetricSpecification': {
                'PredefinedMetricType': 'LambdaProvisionedConcurrencyUtilization'
            }
        }
    )
```

## Cost Analysis

```python
# cost_analyzer.py
import boto3
from datetime import datetime, timedelta
import pandas as pd

class ServerlessCostAnalyzer:
    def __init__(self):
        self.cloudwatch = boto3.client('cloudwatch')
        self.ce = boto3.client('ce')
    
    def analyze_lambda_costs(self, function_name: str, days=30):
        """Analyze Lambda function costs"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Get invocation count
        invocations = self.cloudwatch.get_metric_statistics(
            Namespace='AWS/Lambda',
            MetricName='Invocations',
            Dimensions=[{'Name': 'FunctionName', 'Value': function_name}],
            StartTime=start_date,
            EndTime=end_date,
            Period=86400,
            Statistics=['Sum']
        )
        
        # Get duration
        duration = self.cloudwatch.get_metric_statistics(
            Namespace='AWS/Lambda',
            MetricName='Duration',
            Dimensions=[{'Name': 'FunctionName', 'Value': function_name}],
            StartTime=start_date,
            EndTime=end_date,
            Period=86400,
            Statistics=['Average']
        )
        
        # Calculate costs
        total_invocations = sum(d['Sum'] for d in invocations['Datapoints'])
        avg_duration_ms = sum(d['Average'] for d in duration['Datapoints']) / len(duration['Datapoints'])
        
        # Lambda pricing (simplified)
        request_cost = (total_invocations / 1_000_000) * 0.20  # $0.20 per 1M requests
        compute_cost = (total_invocations * avg_duration_ms / 1000 * 3008 / 1024) * 0.0000166667  # GB-seconds
        
        total_cost = request_cost + compute_cost
        
        return {
            'total_invocations': total_invocations,
            'avg_duration_ms': avg_duration_ms,
            'request_cost': request_cost,
            'compute_cost': compute_cost,
            'total_cost': total_cost,
            'cost_per_invocation': total_cost / total_invocations if total_invocations > 0 else 0
        }
    
    def compare_with_ec2(self, lambda_cost: float, requests_per_second: float):
        """Compare Lambda costs with EC2"""
        # EC2 pricing (example: t3.medium)
        ec2_hourly_cost = 0.0416
        ec2_monthly_cost = ec2_hourly_cost * 24 * 30
        
        # Calculate break-even point
        break_even_requests = ec2_monthly_cost / (lambda_cost / (requests_per_second * 86400 * 30))
        
        return {
            'lambda_monthly_cost': lambda_cost,
            'ec2_monthly_cost': ec2_monthly_cost,
            'recommendation': 'Lambda' if lambda_cost < ec2_monthly_cost else 'EC2',
            'savings': abs(lambda_cost - ec2_monthly_cost),
            'break_even_rps': break_even_requests
        }
```

## Monitoring Dashboard

```python
# monitoring.py
import boto3
from aws_xray_sdk.core import xray_recorder
from aws_xray_sdk.core import patch_all

patch_all()

@xray_recorder.capture('predict')
def predict_with_tracing(features):
    """Prediction with X-Ray tracing"""
    with xray_recorder.capture('load_model'):
        model = load_model()
    
    with xray_recorder.capture('inference'):
        prediction = model.predict(features)
    
    return prediction

# CloudWatch custom metrics
def publish_custom_metrics(prediction_time, model_version):
    """Publish custom metrics to CloudWatch"""
    cloudwatch = boto3.client('cloudwatch')
    
    cloudwatch.put_metric_data(
        Namespace='MLInference',
        MetricData=[
            {
                'MetricName': 'PredictionLatency',
                'Value': prediction_time,
                'Unit': 'Milliseconds',
                'Dimensions': [
                    {'Name': 'ModelVersion', 'Value': model_version}
                ]
            },
            {
                'MetricName': 'PredictionCount',
                'Value': 1,
                'Unit': 'Count',
                'Dimensions': [
                    {'Name': 'ModelVersion', 'Value': model_version}
                ]
            }
        ]
    )
```

## Performance Optimization

```mermaid
graph LR
    A[Request] --> B{Cache Hit?}
    B -->|Yes| C[Return Cached]
    B -->|No| D{Warm Start?}
    D -->|Yes| E[Load from /tmp]
    D -->|No| F[Download from S3]
    F --> G[Save to /tmp]
    G --> H[Predict]
    E --> H
    H --> I[Cache Result]
    I --> J[Return]
    C --> J
```

## Key Features

- Serverless architecture
- Cold start optimization
- Result caching
- Auto-scaling
- Cost optimization
- Distributed tracing

## Resume Talking Points

- "Built serverless ML platform handling 1M+ requests/day"
- "Reduced cold start time by 80% through optimization"
- "Achieved 60% cost savings vs traditional EC2 deployment"
- "Implemented auto-scaling serving 10K concurrent requests"
