# Project 11: ML Model Explainability & Interpretability Platform

## Overview

Build a comprehensive explainability platform that provides model interpretations, feature importance analysis, and bias detection for production ML models.

## Architecture

```mermaid
graph TB
    subgraph "Model Layer"
        A[Production Models] --> B[Prediction API]
        B --> C[Explanation Engine]
    end
    
    subgraph "Explainability Methods"
        C --> D[SHAP]
        C --> E[LIME]
        C --> F[Integrated Gradients]
        C --> G[Attention Weights]
    end
    
    subgraph "Analysis"
        D --> H[Feature Importance]
        E --> H
        F --> H
        G --> H
        H --> I[Global Explanations]
        H --> J[Local Explanations]
    end
    
    subgraph "Bias Detection"
        B --> K[Fairness Metrics]
        K --> L[Demographic Parity]
        K --> M[Equal Opportunity]
        K --> N[Disparate Impact]
    end
    
    subgraph "Visualization"
        I --> O[Dashboard]
        J --> O
        L --> O
        M --> O
        N --> O
        O --> P[Interactive Reports]
    end
    
    subgraph "Compliance"
        P --> Q[Audit Logs]
        Q --> R[Regulatory Reports]
    end
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Explainability | SHAP, LIME, Captum |
| Bias Detection | Fairlearn, AIF360 |
| Visualization | Plotly, Streamlit |
| Backend | FastAPI, Flask |
| Storage | PostgreSQL, MongoDB |
| Monitoring | Prometheus, Grafana |

## SHAP Implementation

```python
# shap_explainer.py
import shap
import numpy as np
import pandas as pd
from typing import Dict, List
import matplotlib.pyplot as plt

class SHAPExplainer:
    def __init__(self, model, background_data: pd.DataFrame):
        self.model = model
        self.background_data = background_data
        self.explainer = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer based on model type"""
        if hasattr(self.model, 'predict_proba'):
            # Tree-based models
            self.explainer = shap.TreeExplainer(self.model)
        else:
            # Model-agnostic
            self.explainer = shap.KernelExplainer(
                self.model.predict,
                shap.sample(self.background_data, 100)
            )
    
    def explain_prediction(self, instance: np.ndarray) -> Dict:
        """Generate explanation for single prediction"""
        shap_values = self.explainer.shap_values(instance)
        
        if isinstance(shap_values, list):
            # Multi-class classification
            shap_values = shap_values[1]  # Positive class
        
        explanation = {
            'shap_values': shap_values.tolist(),
            'base_value': self.explainer.expected_value,
            'feature_names': self.background_data.columns.tolist(),
            'feature_values': instance.tolist()
        }
        
        return explanation
    
    def global_feature_importance(self) -> pd.DataFrame:
        """Calculate global feature importance"""
        shap_values = self.explainer.shap_values(self.background_data)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        importance = pd.DataFrame({
            'feature': self.background_data.columns,
            'importance': np.abs(shap_values).mean(axis=0)
        }).sort_values('importance', ascending=False)
        
        return importance
    
    def generate_waterfall_plot(self, instance: np.ndarray, save_path: str):
        """Generate waterfall plot for single prediction"""
        shap_values = self.explainer.shap_values(instance)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=self.explainer.expected_value,
                data=instance[0],
                feature_names=self.background_data.columns.tolist()
            )
        )
        plt.savefig(save_path)
        plt.close()
    
    def generate_summary_plot(self, save_path: str):
        """Generate summary plot for all features"""
        shap_values = self.explainer.shap_values(self.background_data)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        shap.summary_plot(
            shap_values,
            self.background_data,
            show=False
        )
        plt.savefig(save_path)
        plt.close()
    
    def generate_dependence_plot(self, feature: str, save_path: str):
        """Generate dependence plot for specific feature"""
        shap_values = self.explainer.shap_values(self.background_data)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        shap.dependence_plot(
            feature,
            shap_values,
            self.background_data,
            show=False
        )
        plt.savefig(save_path)
        plt.close()
```

## LIME Implementation

```python
# lime_explainer.py
from lime import lime_tabular
import numpy as np
import pandas as pd

class LIMEExplainer:
    def __init__(self, model, training_data: pd.DataFrame, 
                 feature_names: List[str], class_names: List[str]):
        self.model = model
        self.explainer = lime_tabular.LimeTabularExplainer(
            training_data.values,
            feature_names=feature_names,
            class_names=class_names,
            mode='classification'
        )
    
    def explain_instance(self, instance: np.ndarray, num_features: int = 10):
        """Generate LIME explanation for instance"""
        explanation = self.explainer.explain_instance(
            instance[0],
            self.model.predict_proba,
            num_features=num_features
        )
        
        # Extract explanation data
        exp_list = explanation.as_list()
        
        return {
            'features': [item[0] for item in exp_list],
            'weights': [item[1] for item in exp_list],
            'prediction': explanation.predict_proba.tolist(),
            'score': explanation.score
        }
    
    def generate_html_explanation(self, instance: np.ndarray, save_path: str):
        """Generate HTML visualization"""
        explanation = self.explainer.explain_instance(
            instance[0],
            self.model.predict_proba,
            num_features=10
        )
        
        explanation.save_to_file(save_path)
```

## Bias Detection

```python
# bias_detector.py
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
    MetricFrame
)
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
import pandas as pd
import numpy as np

class BiasDetector:
    def __init__(self, sensitive_features: List[str]):
        self.sensitive_features = sensitive_features
    
    def calculate_fairness_metrics(self, y_true, y_pred, sensitive_attrs):
        """Calculate comprehensive fairness metrics"""
        metrics = {}
        
        # Demographic parity
        metrics['demographic_parity'] = demographic_parity_difference(
            y_true, y_pred, sensitive_features=sensitive_attrs
        )
        
        # Equalized odds
        metrics['equalized_odds'] = equalized_odds_difference(
            y_true, y_pred, sensitive_features=sensitive_attrs
        )
        
        # Group-wise metrics
        metric_frame = MetricFrame(
            metrics={
                'accuracy': lambda y_t, y_p: (y_t == y_p).mean(),
                'precision': lambda y_t, y_p: (y_t & y_p).sum() / y_p.sum() if y_p.sum() > 0 else 0,
                'recall': lambda y_t, y_p: (y_t & y_p).sum() / y_t.sum() if y_t.sum() > 0 else 0
            },
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_attrs
        )
        
        metrics['group_metrics'] = metric_frame.by_group.to_dict()
        
        return metrics
    
    def detect_disparate_impact(self, y_pred, sensitive_attrs, threshold=0.8):
        """Detect disparate impact"""
        groups = np.unique(sensitive_attrs)
        
        # Calculate positive rate for each group
        positive_rates = {}
        for group in groups:
            mask = sensitive_attrs == group
            positive_rates[group] = y_pred[mask].mean()
        
        # Calculate disparate impact ratio
        min_rate = min(positive_rates.values())
        max_rate = max(positive_rates.values())
        
        disparate_impact_ratio = min_rate / max_rate if max_rate > 0 else 0
        
        return {
            'disparate_impact_ratio': disparate_impact_ratio,
            'has_disparate_impact': disparate_impact_ratio < threshold,
            'group_positive_rates': positive_rates
        }
    
    def generate_bias_report(self, y_true, y_pred, sensitive_attrs, 
                           feature_names: List[str]) -> Dict:
        """Generate comprehensive bias report"""
        report = {
            'fairness_metrics': self.calculate_fairness_metrics(
                y_true, y_pred, sensitive_attrs
            ),
            'disparate_impact': self.detect_disparate_impact(
                y_pred, sensitive_attrs
            ),
            'recommendations': self._generate_recommendations(
                y_true, y_pred, sensitive_attrs
            )
        }
        
        return report
    
    def _generate_recommendations(self, y_true, y_pred, sensitive_attrs):
        """Generate recommendations to mitigate bias"""
        recommendations = []
        
        fairness = self.calculate_fairness_metrics(y_true, y_pred, sensitive_attrs)
        
        if abs(fairness['demographic_parity']) > 0.1:
            recommendations.append({
                'issue': 'High demographic parity difference',
                'severity': 'high',
                'suggestion': 'Consider reweighting training data or using fairness constraints'
            })
        
        if abs(fairness['equalized_odds']) > 0.1:
            recommendations.append({
                'issue': 'High equalized odds difference',
                'severity': 'high',
                'suggestion': 'Apply post-processing techniques like threshold optimization'
            })
        
        return recommendations
```

## Explainability API

```python
# explainability_api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI()

# Load model and explainers
model = joblib.load('model.pkl')
shap_explainer = SHAPExplainer(model, background_data)
lime_explainer = LIMEExplainer(model, training_data, feature_names, class_names)
bias_detector = BiasDetector(sensitive_features=['gender', 'race'])

class PredictionRequest(BaseModel):
    features: List[float]
    explain_method: str = 'shap'  # shap, lime, both

class BiasAnalysisRequest(BaseModel):
    y_true: List[int]
    y_pred: List[int]
    sensitive_attrs: List[str]

@app.post("/predict/explain")
async def predict_with_explanation(request: PredictionRequest):
    """Get prediction with explanation"""
    try:
        instance = np.array([request.features])
        
        # Get prediction
        prediction = model.predict(instance)[0]
        probability = model.predict_proba(instance)[0].tolist()
        
        # Generate explanations
        explanations = {}
        
        if request.explain_method in ['shap', 'both']:
            explanations['shap'] = shap_explainer.explain_prediction(instance)
        
        if request.explain_method in ['lime', 'both']:
            explanations['lime'] = lime_explainer.explain_instance(instance)
        
        return {
            'prediction': int(prediction),
            'probability': probability,
            'explanations': explanations
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model/feature-importance")
async def get_feature_importance():
    """Get global feature importance"""
    importance = shap_explainer.global_feature_importance()
    return importance.to_dict(orient='records')

@app.post("/model/bias-analysis")
async def analyze_bias(request: BiasAnalysisRequest):
    """Analyze model for bias"""
    try:
        y_true = np.array(request.y_true)
        y_pred = np.array(request.y_pred)
        sensitive_attrs = np.array(request.sensitive_attrs)
        
        report = bias_detector.generate_bias_report(
            y_true, y_pred, sensitive_attrs, feature_names
        )
        
        return report
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "explainers": ["shap", "lime"]}
```

## Interactive Dashboard

```python
# dashboard.py
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

st.set_page_config(page_title="ML Explainability Dashboard", layout="wide")

st.title("🔍 ML Model Explainability Dashboard")

# Sidebar
st.sidebar.header("Configuration")
model_name = st.sidebar.selectbox("Select Model", ["fraud-detection", "credit-scoring"])
explain_method = st.sidebar.radio("Explanation Method", ["SHAP", "LIME", "Both"])

# Main content
tab1, tab2, tab3, tab4 = st.tabs([
    "Global Explanations", 
    "Local Explanations", 
    "Bias Analysis",
    "Model Comparison"
])

with tab1:
    st.header("Global Feature Importance")
    
    # Get feature importance
    importance_df = get_feature_importance(model_name)
    
    # Plot
    fig = px.bar(
        importance_df.head(20),
        x='importance',
        y='feature',
        orientation='h',
        title='Top 20 Most Important Features'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # SHAP summary plot
    st.subheader("SHAP Summary Plot")
    st.image(f"plots/{model_name}_shap_summary.png")

with tab2:
    st.header("Local Explanation")
    
    # Input features
    st.subheader("Enter Feature Values")
    features = {}
    cols = st.columns(3)
    
    for idx, feature in enumerate(feature_names):
        with cols[idx % 3]:
            features[feature] = st.number_input(feature, value=0.0)
    
    if st.button("Explain Prediction"):
        # Get explanation
        instance = np.array([list(features.values())])
        explanation = get_explanation(model_name, instance, explain_method)
        
        # Display prediction
        st.metric("Prediction", explanation['prediction'])
        st.metric("Confidence", f"{max(explanation['probability']):.2%}")
        
        # Waterfall plot
        st.subheader("Feature Contributions")
        fig = create_waterfall_plot(explanation['shap'])
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("Bias Analysis")
    
    # Upload data
    uploaded_file = st.file_uploader("Upload predictions CSV", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        # Select sensitive attribute
        sensitive_attr = st.selectbox("Sensitive Attribute", df.columns)
        
        # Calculate metrics
        bias_report = analyze_bias(
            df['y_true'].values,
            df['y_pred'].values,
            df[sensitive_attr].values
        )
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Demographic Parity",
                f"{bias_report['fairness_metrics']['demographic_parity']:.3f}"
            )
        
        with col2:
            st.metric(
                "Equalized Odds",
                f"{bias_report['fairness_metrics']['equalized_odds']:.3f}"
            )
        
        with col3:
            st.metric(
                "Disparate Impact Ratio",
                f"{bias_report['disparate_impact']['disparate_impact_ratio']:.3f}"
            )
        
        # Group metrics
        st.subheader("Performance by Group")
        group_metrics_df = pd.DataFrame(
            bias_report['fairness_metrics']['group_metrics']
        )
        st.dataframe(group_metrics_df)
        
        # Recommendations
        st.subheader("Recommendations")
        for rec in bias_report['recommendations']:
            st.warning(f"**{rec['issue']}**: {rec['suggestion']}")

with tab4:
    st.header("Model Comparison")
    
    models = st.multiselect("Select Models", ["model-v1", "model-v2", "model-v3"])
    
    if models:
        comparison_data = compare_models(models)
        
        # Accuracy comparison
        fig = go.Figure(data=[
            go.Bar(name='Accuracy', x=models, y=comparison_data['accuracy']),
            go.Bar(name='Fairness Score', x=models, y=comparison_data['fairness'])
        ])
        fig.update_layout(title='Model Performance Comparison')
        st.plotly_chart(fig, use_container_width=True)
```

## Compliance Reporting

```python
# compliance_reporter.py
from datetime import datetime
from typing import Dict, List
import json

class ComplianceReporter:
    def __init__(self, model_name: str, model_version: str):
        self.model_name = model_name
        self.model_version = model_version
    
    def generate_model_card(self, metrics: Dict, explanations: Dict) -> str:
        """Generate model card for compliance"""
        card = f"""
# Model Card: {self.model_name} v{self.model_version}

## Model Details
- **Model Type**: {metrics.get('model_type', 'N/A')}
- **Training Date**: {metrics.get('training_date', 'N/A')}
- **Framework**: {metrics.get('framework', 'N/A')}

## Intended Use
- **Primary Use**: {metrics.get('primary_use', 'N/A')}
- **Out-of-Scope Uses**: {metrics.get('out_of_scope', 'N/A')}

## Performance Metrics
- **Accuracy**: {metrics.get('accuracy', 0):.3f}
- **Precision**: {metrics.get('precision', 0):.3f}
- **Recall**: {metrics.get('recall', 0):.3f}
- **F1 Score**: {metrics.get('f1', 0):.3f}

## Fairness Metrics
- **Demographic Parity**: {metrics.get('demographic_parity', 0):.3f}
- **Equalized Odds**: {metrics.get('equalized_odds', 0):.3f}
- **Disparate Impact Ratio**: {metrics.get('disparate_impact', 0):.3f}

## Explainability
- **Method**: SHAP, LIME
- **Top Features**: {', '.join(explanations.get('top_features', []))}

## Limitations
{metrics.get('limitations', 'N/A')}

## Ethical Considerations
{metrics.get('ethical_considerations', 'N/A')}

---
Generated: {datetime.now().isoformat()}
        """
        
        return card
    
    def generate_audit_report(self, predictions: List[Dict]) -> Dict:
        """Generate audit report for regulatory compliance"""
        report = {
            'model_name': self.model_name,
            'model_version': self.model_version,
            'report_date': datetime.now().isoformat(),
            'total_predictions': len(predictions),
            'explained_predictions': sum(
                1 for p in predictions if 'explanation' in p
            ),
            'bias_checks_performed': True,
            'compliance_status': 'COMPLIANT'
        }
        
        return report
```

## Key Features

- SHAP and LIME explanations
- Global and local interpretability
- Bias detection and fairness metrics
- Interactive dashboards
- Compliance reporting
- Model cards generation

## Resume Talking Points

- "Built explainability platform providing interpretations for 100K+ predictions daily"
- "Implemented bias detection reducing unfair outcomes by 40%"
- "Created compliance reporting system meeting GDPR/CCPA requirements"
- "Developed interactive dashboards for non-technical stakeholders"
