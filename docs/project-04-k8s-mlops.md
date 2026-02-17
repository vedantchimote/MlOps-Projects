# Project 4: Kubernetes-Native MLOps Platform

## Overview

Build a cloud-native MLOps platform using Kubernetes with custom operators for ML workflows, GPU resource management, and multi-tenant model serving.

## Architecture

```mermaid
graph TB
    subgraph "Kubernetes Cluster"
        subgraph "Control Plane"
            A[ML Operator] -->|Manages| B[Training Jobs]
            A -->|Manages| C[Serving Deployments]
            A -->|Manages| D[Pipelines]
        end
        
        subgraph "Training"
            B --> E[GPU Node Pool]
            E --> F[TensorFlow Jobs]
            E --> G[PyTorch Jobs]
            E --> H[Distributed Training]
        end
        
        subgraph "Serving"
            C --> I[CPU Node Pool]
            I --> J[Model Server v1]
            I --> K[Model Server v2]
            I --> L[Model Server v3]
        end
        
        subgraph "Storage"
            M[PVC] --> N[Models]
            M --> O[Datasets]
            M --> P[Artifacts]
        end
        
        subgraph "Service Mesh"
            Q[Istio] --> J
            Q --> K
            Q --> L
            Q --> R[Traffic Management]
            Q --> S[Observability]
        end
    end
    
    subgraph "External"
        T[Users] --> Q
        U[CI/CD] --> A
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | Kubernetes |
| ML Framework | Kubeflow, Argo Workflows |
| Service Mesh | Istio |
| GPU Management | NVIDIA GPU Operator |
| Storage | Rook/Ceph, NFS |
| Monitoring | Prometheus, Grafana |

## Custom ML Operator

```yaml
# ml-operator-crd.yaml
apiVersion: apiextensions.k8s.io/v1
kind: CustomResourceDefinition
metadata:
  name: mltrainings.mlops.example.com
spec:
  group: mlops.example.com
  versions:
    - name: v1
      served: true
      storage: true
      schema:
        openAPIV3Schema:
          type: object
          properties:
            spec:
              type: object
              properties:
                framework:
                  type: string
                  enum: [tensorflow, pytorch, sklearn]
                modelName:
                  type: string
                gpuCount:
                  type: integer
                  minimum: 0
                  maximum: 8
                distributed:
                  type: boolean
                hyperparameters:
                  type: object
                dataPath:
                  type: string
                outputPath:
                  type: string
  scope: Namespaced
  names:
    plural: mltrainings
    singular: mltraining
    kind: MLTraining
    shortNames:
    - mlt
```

### Training Job Example

```yaml
# training-job.yaml
apiVersion: mlops.example.com/v1
kind: MLTraining
metadata:
  name: fraud-detection-training
  namespace: ml-team-a
spec:
  framework: pytorch
  modelName: fraud-detector
  gpuCount: 4
  distributed: true
  hyperparameters:
    learning_rate: 0.001
    batch_size: 128
    epochs: 50
  dataPath: s3://ml-data/fraud-dataset
  outputPath: s3://ml-models/fraud-detector
  resources:
    requests:
      memory: "16Gi"
      nvidia.com/gpu: 4
    limits:
      memory: "32Gi"
      nvidia.com/gpu: 4
```

## GPU Resource Management

```mermaid
graph LR
    subgraph "GPU Scheduling"
        A[Training Request] --> B{GPU Available?}
        B -->|Yes| C[Allocate GPU]
        B -->|No| D[Queue Request]
        D --> E[Priority Queue]
        E -->|GPU Free| C
        C --> F[Start Training]
    end
    
    subgraph "Auto-Scaling"
        G[GPU Utilization] --> H{> 80%?}
        H -->|Yes| I[Scale Up Nodes]
        H -->|No| J{< 20%?}
        J -->|Yes| K[Scale Down Nodes]
    end
```

### GPU Node Configuration

```yaml
# gpu-nodepool.yaml
apiVersion: v1
kind: Node
metadata:
  name: gpu-node-1
  labels:
    node-type: gpu
    gpu-type: nvidia-a100
spec:
  taints:
  - key: nvidia.com/gpu
    value: "true"
    effect: NoSchedule
---
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: nvidia-device-plugin
  namespace: kube-system
spec:
  selector:
    matchLabels:
      name: nvidia-device-plugin
  template:
    metadata:
      labels:
        name: nvidia-device-plugin
    spec:
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      containers:
      - image: nvcr.io/nvidia/k8s-device-plugin:v0.14.0
        name: nvidia-device-plugin
        securityContext:
          allowPrivilegeEscalation: false
          capabilities:
            drop: ["ALL"]
        volumeMounts:
        - name: device-plugin
          mountPath: /var/lib/kubelet/device-plugins
      volumes:
      - name: device-plugin
        hostPath:
          path: /var/lib/kubelet/device-plugins
```

## Multi-Tenant Model Serving

```yaml
# model-serving.yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: fraud-detector
  namespace: team-a
spec:
  predictor:
    minReplicas: 2
    maxReplicas: 10
    scaleTarget: 80
    scaleMetric: concurrency
    pytorch:
      storageUri: s3://ml-models/fraud-detector/v1
      resources:
        requests:
          cpu: "1"
          memory: 2Gi
        limits:
          cpu: "2"
          memory: 4Gi
      env:
      - name: STORAGE_URI
        value: s3://ml-models/fraud-detector/v1
---
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: fraud-detector-routing
  namespace: team-a
spec:
  hosts:
  - fraud-detector.team-a.svc.cluster.local
  http:
  - match:
    - headers:
        version:
          exact: v1
    route:
    - destination:
        host: fraud-detector-v1
        port:
          number: 80
      weight: 90
    - destination:
        host: fraud-detector-v2
        port:
          number: 80
      weight: 10
```

## Distributed Training

```python
# distributed_training.py
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os

def setup_distributed():
    """Initialize distributed training"""
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank

def train_distributed(model, train_loader, epochs):
    local_rank = setup_distributed()
    
    # Wrap model with DDP
    model = model.to(local_rank)
    ddp_model = DDP(model, device_ids=[local_rank])
    
    optimizer = torch.optim.Adam(ddp_model.parameters())
    
    for epoch in range(epochs):
        ddp_model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(local_rank), target.to(local_rank)
            
            optimizer.zero_grad()
            output = ddp_model(data)
            loss = torch.nn.functional.cross_entropy(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 100 == 0 and dist.get_rank() == 0:
                print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item()}')
    
    dist.destroy_process_group()

# Kubernetes Job for distributed training
```

```yaml
# distributed-training-job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: distributed-training
spec:
  parallelism: 4
  completions: 4
  template:
    spec:
      containers:
      - name: pytorch
        image: pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime
        command:
        - torchrun
        - --nproc_per_node=4
        - --nnodes=1
        - train.py
        resources:
          limits:
            nvidia.com/gpu: 4
        env:
        - name: MASTER_ADDR
          value: "distributed-training-0"
        - name: MASTER_PORT
          value: "29500"
      restartPolicy: OnFailure
```

## Pipeline Orchestration

```yaml
# argo-workflow.yaml
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: ml-pipeline-
spec:
  entrypoint: ml-pipeline
  templates:
  - name: ml-pipeline
    steps:
    - - name: data-preprocessing
        template: preprocess
    - - name: model-training
        template: train
    - - name: model-evaluation
        template: evaluate
    - - name: model-deployment
        template: deploy
        when: "{{steps.evaluate.outputs.parameters.accuracy}} > 0.85"
  
  - name: preprocess
    container:
      image: ml-pipeline:preprocess
      command: [python, preprocess.py]
  
  - name: train
    container:
      image: ml-pipeline:train
      command: [python, train.py]
      resources:
        limits:
          nvidia.com/gpu: 2
  
  - name: evaluate
    container:
      image: ml-pipeline:evaluate
      command: [python, evaluate.py]
    outputs:
      parameters:
      - name: accuracy
        valueFrom:
          path: /tmp/accuracy.txt
  
  - name: deploy
    container:
      image: ml-pipeline:deploy
      command: [kubectl, apply, -f, deployment.yaml]
```

## Resource Quotas & Limits

```yaml
# resource-quota.yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: ml-team-quota
  namespace: team-a
spec:
  hard:
    requests.cpu: "100"
    requests.memory: 200Gi
    requests.nvidia.com/gpu: "8"
    limits.cpu: "200"
    limits.memory: 400Gi
    limits.nvidia.com/gpu: "8"
    persistentvolumeclaims: "10"
---
apiVersion: v1
kind: LimitRange
metadata:
  name: ml-limits
  namespace: team-a
spec:
  limits:
  - max:
      cpu: "16"
      memory: 64Gi
      nvidia.com/gpu: "4"
    min:
      cpu: "1"
      memory: 1Gi
    type: Container
```

## Key Features

- Custom Kubernetes operators for ML workflows
- GPU resource management and scheduling
- Multi-tenant isolation
- Distributed training support
- Auto-scaling based on workload
- Service mesh for traffic management

## Resume Talking Points

- "Built Kubernetes-native MLOps platform serving 50+ data scientists"
- "Implemented custom operators reducing deployment complexity by 60%"
- "Managed GPU cluster with 95% utilization through intelligent scheduling"
- "Enabled distributed training reducing training time by 75%"
