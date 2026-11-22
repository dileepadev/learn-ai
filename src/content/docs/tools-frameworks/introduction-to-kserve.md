---
title: Introduction to KServe - Standardized Model Serving on Kubernetes
description: Learn how KServe's InferenceService resource deploys models on Kubernetes with autoscaling, canary rollouts, and a standard inference protocol.
---

KServe is a Kubernetes-native model serving platform, originally developed as part of the Kubeflow project. It turns "deploy this model" into a single declarative Kubernetes resource, and handles the networking, autoscaling, and runtime details that otherwise have to be rebuilt for every model.

## The InferenceService

You describe the model you want served, and KServe creates the deployment, service, and routing.

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: sklearn-iris
spec:
  predictor:
    model:
      modelFormat:
        name: sklearn
      storageUri: gs://kfserving-examples/models/sklearn/1.0/model
```

KServe selects a matching **serving runtime** for the declared model format (scikit-learn, XGBoost, PyTorch, TensorFlow, ONNX, Triton, Hugging Face, and others), downloads the model from `storageUri` (object storage such as S3, GCS, or a PVC) and starts a server for it.

## Key Capabilities

- **Autoscaling**: scale on request concurrency, and in serverless mode scale down to zero when idle to save resources (this relies on Knative, while a raw Kubernetes deployment mode is also available).
- **Canary rollouts**: send a percentage of traffic to a new model revision before promoting it.
- **Standard protocols**: a common inference API (including the Open Inference Protocol, also known as V2) so clients are not coupled to a specific runtime.
- **Pre- and post-processing**: a transformer component can sit in front of the predictor to convert raw requests into model inputs.
- **Explainability and monitoring hooks**, and multi-model serving for packing many small models efficiently.

## Serving LLMs

KServe includes Hugging Face and vLLM-based runtimes, so large language models can be deployed with the same resource type, including GPU requests and OpenAI-compatible endpoints. See [vLLM](introduction-to-vllm) for the engine underneath.

## Trade-offs

KServe's value comes from standardization across many models and teams, and it assumes you already operate Kubernetes. Cold starts matter for scale-to-zero, since pulling a large model can take a long time, so consider keeping a minimum replica count for latency-sensitive services. If you are not on Kubernetes or only serve one model, a simpler tool such as [BentoML](introduction-to-bentoml) or a plain service built with [FastAPI](introduction-to-fastapi-for-ml) may be enough. For the broader platform context, see [Kubeflow](introduction-to-kubeflow).
