# PaddleOCR-VL-1.5 (0.9B) Fine-tuning Feasibility Report

## 1. Model Identity

The 0.9B model is **PaddleOCR-VL-1.5**, a Vision-Language Model (VLM), not a traditional OCR pipeline (det+rec).

Architecture:
- **Vision Encoder**: NaViT-style dynamic resolution visual encoder
- **Language Model**: ERNIE-4.5-0.3B (Baidu's lightweight LLM)
- **Total**: ~0.9B parameters

This is fundamentally different from the traditional PaddleOCR det/rec pipeline models (which are trained via `tools/train.py`).

## 2. Training Code Availability

| Component | Available? | Details |
|-----------|-----------|---------|
| Traditional OCR (det/rec/cls) training | **Yes** | `tools/train.py`, 228 YAML configs, loss/optimizer/dataloader all present |
| VL-1.5 (0.9B) training code | **No** | Only inference/deployment pipeline wrappers exist |

VL model code consists entirely of inference wrappers (`paddleocr/_pipelines/paddleocr_vl.py`, `paddleocr/_models/_doc_vlm.py`), with internal implementation delegated to the `paddlex` package. No gradient computation, loss functions, or training loops for the VL model exist in this repository.

## 3. Fine-tuning Implementation Difficulty Assessment

### 3.1 Key Challenges

1. **PaddlePaddle native**: Not in HuggingFace transformers ecosystem. Cannot directly use LoRA/QLoRA PEFT libraries
2. **ERNIE-4.5-0.3B based**: Unlike open-source VLMs (Qwen2-VL, InternVL), training code is not publicly available
3. **Vision-Language alignment**: Projection layer between NaViT + LLM, layer freezing strategy, and data format (conversation template) are undocumented
4. **Data format unknown**: VLM SFT requires `(image, instruction, response)` conversation data, but the template used by this model is not public

### 3.2 Required Engineering Work

| Task | Estimated Effort (1 Senior MLE) | Difficulty |
|------|--------------------------------|------------|
| Model weight structure reverse engineering | 1-2 weeks | Medium |
| PaddlePaddle SFT training loop implementation | 1-2 weeks | Medium-High |
| Data pipeline construction (conversation format) | 1 week | Medium |
| LoRA/PEFT implementation for PaddlePaddle | 1-2 weeks | High |
| Stabilization and debugging | 1-2 weeks | High |
| **Total** | **5-9 weeks** | - |

### 3.3 GPU Cost

| Item | Estimate |
|------|----------|
| Full fine-tuning (0.9B) | Feasible on 1x A100 80GB (bf16: ~4GB weights + ~12GB optimizer state) |
| LoRA fine-tuning | Feasible on 1x A100 40GB or possibly 1x RTX 4090 |
| Training time (~1K samples) | A few hours |
| Cloud cost (A100) | $2-3/hr x few hours = **$10-30** (training itself) |

GPU cost is very low at 0.9B scale. **The bottleneck is engineering effort, not compute cost.**

## 4. Practical Alternatives Comparison

| Option | Implementation Difficulty | Effectiveness | Recommendation |
|--------|--------------------------|---------------|----------------|
| **A. Direct SFT on PaddleOCR-VL-1.5** | Very High (5-9 weeks) | High (domain specialization possible) | Not recommended (low ROI) |
| **B. Fine-tune existing PP-OCRv5 det/rec** | Low (1-2 days) | Medium | **Recommended** (training code fully available) |
| **C. Switch to open-source VLM (e.g., Qwen2-VL-2B) and SFT** | Medium (1-2 weeks) | High | **Strongly recommended** |
| **D. Optimize PaddleOCR-VL via prompt engineering** | Very Low (1 day) | Low-Medium | Worth trying first |

## 5. Conclusion

The 0.9B size is ideal for fine-tuning and GPU costs are minimal. However, the absence of training code combined with the PaddlePaddle-native + ERNIE-based architecture creates a narrow ecosystem that makes implementation costly in engineering terms.

For equivalent effort, fine-tuning an open-source VLM like Qwen2-VL-2B or InternVL2-2B within the HuggingFace ecosystem (using tools like LLaMA-Factory) is significantly faster and more stable.

If the goal is to improve the traditional OCR pipeline (detection + recognition), fine-tuning PP-OCRv5's det/rec models via `tools/train.py` + YAML configs is immediately feasible with small datasets.

**Bottom line**: Engineering infrastructure cost (5-9 weeks) vastly outweighs actual training cost ($10-30). For the same objective, use an open-source VLM or fine-tune PP-OCRv5 det/rec models.
