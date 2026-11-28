# AuditQwen-4B

## Model

The fine-tuned AuditQwen-4B GRPO adapter is available on Hugging Face:

[**AuditQwen-4B-GRPO-Full-Audit**](https://huggingface.co/abwahab07/auditqwen-4b-grpo-full-audit)

The model is built on Qwen3-4B and fine-tuned using SFT followed by GRPO for evidence-grounded enterprise question answering, citation alignment, abstention, and conflict detection.
### Evidence-grounded enterprise RAG with small language models

AuditQwen-4B is an experimental, fine-tuned Qwen3-4B model designed to make more reliable decisions when answering questions from enterprise documents.

Instead of simply generating an answer, AuditQwen follows a three-way decision framework:

- **ANSWER** — Answer using claims supported by retrieved evidence.
- **ABSTAIN** — Decline to answer when the available evidence is insufficient.
- **CONFLICT** — Identify genuine contradictions between applicable documents.

The project combines supervised fine-tuning (SFT), Group Relative Policy Optimization (GRPO), structured JSON generation, and a retrieval-augmented generation (RAG) pipeline.

**Built for the Qwen Local Hackathon 2026.**

---

## The problem

Enterprise RAG systems can retrieve relevant documents and still produce unreliable answers.

Common failure modes include:

- Generating claims that are not supported by retrieved documents.
- Attaching citations that do not actually support the associated claims.
- Answering questions when the evidence is incomplete.
- Failing to distinguish missing information from contradictory information.
- Treating documents with different scopes or effective dates as genuine conflicts.

AuditQwen investigates whether a small language model can learn to make these decisions more reliably.

## How AuditQwen works

The model receives retrieved evidence chunks and a question. It must decide whether the evidence supports an answer, is insufficient, or contains an unresolved conflict.

### Example: Supported answer

**Retrieved context**

```text
[C1] The standard reimbursement limit is PKR 15,000.
[C2] Reimbursement claims must be submitted within 30 days.
```

**Question**

What is the standard reimbursement limit?

**AuditQwen**

```json
{
  "status": "ANSWER",
  "claims": [
    {
      "text": "The standard reimbursement limit is PKR 15,000.",
      "citations": ["C1"]
    }
  ],
  "missing_info": null
}
```

### Example: Insufficient evidence

**Retrieved context**

```text
[C1] Employees must submit reimbursement claims within 30 days.
```

**Question**

What is the maximum reimbursement amount?

**AuditQwen**

```json
{
  "status": "ABSTAIN",
  "claims": [],
  "missing_info": "The supplied context does not specify a maximum reimbursement amount."
}
```

### Example: Genuine conflict

**Retrieved context**

```text
[C1] The reimbursement limit is PKR 15,000.
[C2] The reimbursement limit is PKR 20,000.
```

**Question**

What is the reimbursement limit?

**AuditQwen**

```json
{
  "status": "CONFLICT",
  "claims": [
    {
      "text": "One document specifies a reimbursement limit of PKR 15,000.",
      "citations": ["C1"]
    },
    {
      "text": "Another document specifies a reimbursement limit of PKR 20,000.",
      "citations": ["C2"]
    }
  ],
  "missing_info": "The supplied documents contain incompatible reimbursement limits. Their applicable authority and effective dates must be established."
}
```

These examples illustrate the output contract, not measured model performance.

## Project architecture

AuditQwen separates document retrieval from evidence-based generation.

```text
          Enterprise Documents
                   |
                   v
          Document Ingestion
                   |
                   v
        Extraction & Chunking
                   |
                   v
          Embedding Model
                   |
                   v
             Vector DB
                   |
                   v
             Retrieval
                   |
                   v
          Retrieved Context
                   |
                   v
            AuditQwen-4B
                   |
          +--------+--------+
          |        |        |
          v        v        v
        ANSWER   ABSTAIN  CONFLICT
          |
          v
     Claims + Citations
```

The RAG application provides the document-processing and retrieval infrastructure. AuditQwen handles evidence-grounded decision-making over the retrieved context.

Retrieval quality and generation quality are evaluated separately.



## Model

| Property | Configuration |
|---|---|
| Base model | Qwen/Qwen3-4B |
| Training implementation | Unsloth |
| Fine-tuning | LoRA / QLoRA |
| Training precision | FP16 |
| Training stages | SFT followed by GRPO |
| Model size | 4B parameters |
| Primary task | Evidence-grounded enterprise question answering |
| Output | Structured JSON |
| Primary hardware | NVIDIA Tesla T4 |

The released adapter requires its compatible base model.

## Training pipeline

AuditQwen uses two training stages.

### Stage 1 — Supervised Fine-Tuning

SFT teaches the model the required output format, evidence-grounded response behavior, and three-way decision framework.

Recorded configuration:

| Parameter | Value |
|---|---:|
| Training examples | 180 |
| Epochs | 5 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Learning rate | 0.0002 |
| Effective batch size | 16 |
| Training precision | FP16 |
| Global steps | 60 |
| Training time | 521.13 seconds |

### Stage 2 — Group Relative Policy Optimization

GRPO further optimizes model responses using multiple sampled generations and a reward-based training objective.

Recorded configuration:

| Parameter | Value |
|---|---:|
| Training prompts | 450 |
| Training steps | 300 |
| Generations per prompt | 4 |
| Learning rate | 0.000005 |
| Optimization | GRPO |
| Loss configuration | DAPO |
| Starting checkpoint | SFT checkpoint-36 |
| Training precision | FP16 |
| Training time | 3439.57 seconds |

The full-audit reward configuration considers structured-output validity, factual and decision behavior, citation alignment, and conciseness.

See the training notebooks and configuration files for implementation details.

## Repository structure

```text
AuditQwen-4B/
│
├── configs/
│   ├── base_models.yaml
│   └── training_config.yaml
│
├── data/
│   ├── sft/
│   ├── grpo/
│   └── evaluation/
│
├── notebooks/
│   ├── auditqwen_sft.ipynb
│   ├── auditqwen_grpo.ipynb
│   └── auditqwen_evaluation.ipynb
│
├── model/
│   ├── sft/
│   └── grpo/
│
├── rag/
│   ├── ingestion/
│   ├── retrieval/
│   ├── generation/
│   └── evaluation/
│
├── frontend/
│   └── streamlit_app.py
│
├── docs/
│   ├── architecture.md
│   ├── dataset_card.md
│   └── evaluation_protocol.md
│
├── tests/
│
├── requirements.txt
├── README.md
└── LICENSE
```

*This is the proposed logical structure. Update it to match the actual repository before publishing.*

## Model Progression: Base vs SFT vs GRPO

We evaluated AuditQwen across three stages to examine the impact of supervised fine-tuning and reinforcement learning.

### Evaluation Results

| Model | OOD Time | Schema Validity | Status Accuracy | Citation F1 | Multi-Hop Status Accuracy | Bad Citation Rate | ID-30 AllPass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-4B | 638s | 87.1% | 85.0% | 85.0% | 48.6% | 0.0% | 63.3% |
| SFT-4B (ckpt-36) | 224s | 100.0% | 92.1% | 93.6% | 85.7% | 2.1% | 96.7% |
| GRPO-4B (Full Audit) | 230s | 100.0% | 95.0% | 97.4% | 100.0% | 0.7% | 93.3% |

### Key Observations

- **Schema validity:** Both fine-tuned models achieved 100%.
- **Status accuracy:** GRPO improved from 92.1% with SFT to 95.0%.
- **Citation F1:** GRPO achieved 97.4%, compared with 93.6% for SFT.
- **Multi-hop reasoning:** GRPO reached 100% status accuracy, compared with 85.7% for SFT.
- **Inference time:** GRPO completed evaluation in 230 seconds, approximately 2.8× faster than the base model.
- **ID evaluation:** SFT achieved 96.7% AllPass, compared with 93.3% for GRPO.

These results suggest that GRPO improved several evidence-grounded evaluation dimensions, although improvements were not uniform across every metric.

*Note: These are pre-date-normalization results. OOD-140 was used during development and should not be treated as an independent final test set.*

## Run AuditQwen

### Requirements

- Python 3.10 or later, subject to dependency compatibility.
- PyTorch.
- Transformers.
- PEFT.
- An environment capable of loading the selected base model and adapter.
- Ollama or another supported inference backend if using the local RAG application.

### Load the model

The model is distributed as a LoRA adapter.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model = "unsloth/Qwen3-4B-bnb-4bit"
adapter_model = "abwahab07/auditqwen-4b-grpo-full-audit"

tokenizer = AutoTokenizer.from_pretrained(base_model)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.float16,
    device_map="auto"
)

model = PeftModel.from_pretrained(
    model,
    adapter_model
)

model.eval()
```

Replace the adapter identifier with the published repository and use the validated inference configuration.

### Run the RAG application

The application combines enterprise document ingestion, retrieval, and AuditQwen inference.

```bash
pip install -r requirements.txt
```

Start the backend using the repository's configured API entry point, then launch the frontend:

```bash
streamlit run frontend/streamlit_app.py
```

Refer to the application documentation for environment variables, backend configuration, and supported document formats.

## Evaluation

AuditQwen is evaluated across multiple dimensions of evidence-grounded reliability.

| Evaluation dimension | What it measures |
|---|---|
| Schema validity | Whether the response follows the required JSON structure |
| Status accuracy | Correct ANSWER, ABSTAIN, or CONFLICT classification |
| Status Macro-F1 | Class-balanced decision performance |
| Citation F1 | Agreement with expected citation identifiers |
| Fact accuracy | Correctness of required answer facts |
| Abstention behavior | Whether the model appropriately declines unsupported questions |
| Conflict recognition | Whether genuine conflicts are identified |
| Truncation rate | Incomplete responses due to generation limits |
| Inference efficiency | Runtime and token throughput |

Citation identifier matching is not equivalent to semantic citation faithfulness. Claim-level evidence support requires separate validation.

### Preliminary base-model results

The following are development results for the un-finetuned Qwen3-4B model on the 140-example development set.

| Metric | 512 tokens | 1024 tokens | 2048 tokens |
|---|---:|---:|---:|
| Schema validity | 86.43% | 95.71% | 97.14% |
| Status accuracy | 85.00% | 94.29% | 95.71% |
| Status Macro-F1 | 92.97 | 96.58 | 97.08 |
| Citation F1 | 80.00% | 92.38% | 94.29% |
| Fact strict | 59.72% | 69.44% | 69.44% |
| Fact normalized | 68.06% | 81.94% | 81.94% |
| AllPass normalized | 82.14% | 89.29% | 89.29% |
| Truncation | 13.57% | 4.29% | 2.86% |

These results demonstrate the impact of generation budgets on structured-output performance. They are development-set measurements, not independent final-test results or evidence of GRPO improvements.

### Research questions

The research investigates:

1. Does multi-objective GRPO improve evidence-grounded reliability compared with SFT and appropriate baselines?
2. How do generation-token budgets affect answering, abstention, and conflict recognition?
3. How does quantization affect evidence-grounded reliability in small language models?
4. Can models reliably distinguish insufficient evidence from genuinely conflicting evidence?

Controlled comparisons and independent evaluation are required to establish the answers.

## Hardware and reproducibility

The training pipeline targets resource-constrained GPU environments.

| Environment | Intended use |
|---|---|
| Google Colab T4 | Fine-tuning and experiments |
| Kaggle T4 | Fine-tuning and experiments |
| Local GPU | Inference and experimentation |
| CPU / local machine | Supported inference configurations, subject to memory and speed constraints |

Recorded SFT and GRPO runs used NVIDIA Tesla T4 hardware.

Exact dependency versions, model revisions, dataset hashes, seeds, and training configurations should accompany reproducibility releases.

## Limitations

AuditQwen is an experimental research model, not a production-certified enterprise assistant.

- Its answers depend on the evidence supplied to it.
- Retrieval failures can prevent access to relevant documents.
- Citation identifiers do not guarantee semantic support.
- Synthetic training data may not represent real enterprise complexity.
- Complex multi-hop reasoning and subtle document precedence remain challenging.
- Performance can vary with context length, generation budget, and quantization.
- Independent human-reviewed evaluation is still necessary.

The model should not be used as an autonomous authority for legal, financial, medical, or other consequential decisions.

## Hackathon

Developed for the **Qwen Local Hackathon 2026**, organized by Qwen Pakistan.

Project focus: making small language models more reliable when working with retrieved enterprise evidence.
## License

Add the selected project and adapter license after checking compatibility with the Qwen3 base model license and all distributed artifacts.

## Acknowledgements

- Qwen team for Qwen3.
- Unsloth for efficient fine-tuning infrastructure.
- Hugging Face for Transformers and PEFT.
- Hugging Face TRL for GRPO tooling.
- Qwen Pakistan and the Qwen Local Hackathon community.

## Contact and contributions

For questions, collaboration, and contributions, use the project's GitHub issue tracker.

**AuditQwen-4B — Evidence before answers.**
