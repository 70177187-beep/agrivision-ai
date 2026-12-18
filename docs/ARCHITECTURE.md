# Architecture

```mermaid
flowchart LR
  User --> React
  React --> FastAPI
  FastAPI --> Validation[Image validation and sanitization]
  Validation --> ONNX[ONNX Runtime CPU]
  ONNX --> Gate[Quality and score gates]
  Gate --> SQLite[(SQLite scan history)]
  Validation --> Media[(Local image storage)]
  FastAPI --> Knowledge[Bilingual knowledge base]
  FastAPI --> Report[PDF report]
  Media --> Torch[On-demand PyTorch Grad-CAM]
  Training[Offline training and evaluation] --> ONNX
  Training --> Torch
```

The scan record stores queryable status, confidence, crop and disease alongside the versioned prediction payload and candidates. Feedback, chat messages, and preferences have their own tables. Diseases live in a curated read-only catalog and supported crops are derived from the release metadata. SQLite enables foreign keys and WAL. Uploaded images are decoded and re-encoded as RGB JPEG before inference. Explanations and reports read that same derivative. The API serves media by scan ID and keeps uploads outside the frontend public folder.

The runtime loads ONNX once per artifact signature. Its bounded LRU stores inference results by the SHA-256 hash of the canonical input tensor. PyTorch loads one matching model on demand and retains it for subsequent Grad-CAM requests. Each backend process has its own runtime. Defaults assume a single backend process.

