# ADR-001: Phase 3 Next Steps and Future Direction

## Status
Accepted (2026-02-10)

## Context
- Phase 3 pretraining, LoRA fine-tune, MLP LR diagnostic, and TUM-VI Huber retests are complete.
- Results show strong LoRA transfer, promising MLP higher LR behavior, and noisy TUM-VI behavior dominated by room1.
- TartanIMU (CVPR 2025) demonstrates large-scale IMU pretraining, LoRA adaptation, and online test-time adaptation as a viable roadmap.

## Decision
We will follow a staged validation pipeline before changing defaults or expanding scope:

1. **Baseline parity and cross-validation**
   - Run non-Huber baselines with identical splits and configs used in Huber retest.
   - Report metrics with and without room1 to avoid room1 dominating global averages.

2. **Pretrain vs random comparison**
   - Compare pretrained foundation checkpoint vs random initialization.
   - Evaluate both **LoRA** and **full fine-tune** on the same dataset and folds.

3. **Config updates gated by evidence**
   - Promote Huber to default for TUM-VI only if it improves room2-6 mean without harming room1 stability.
   - Update MLP learning rate to 0.01 only if it consistently improves across at least two datasets/folds.

4. **Production-ready artifacts**
   - Export merged models for inference (ONNX/TensorRT when available).
   - Ensure manifests and metrics are archived for each run.

5. **TartanIMU-inspired roadmap**
   - Use the TartanIMU pipeline as a reference for: large-scale pretraining, LoRA adaptation, and online adaptation.
   - Prioritize evaluation of TartanIMU pretrained weights vs local pretrain when available.

## Consequences
- Decisions will be evidence-driven, reducing regressions caused by noisy labels or dataset outliers.
- Room1 will no longer dominate global metrics; reporting will include both full and room2-6 aggregates.
- Model exports and manifests become mandatory deliverables for each phase milestone.

## Alternatives Considered
- **Immediate default switch to Huber loss**: Rejected until non-Huber parity is confirmed.
- **Global LR increase for MLP without cross-dataset confirmation**: Rejected due to risk of overfitting.
- **Skipping pretrain vs random comparison**: Rejected because it is the key justification for foundation model investment.

## Follow-ups
- Add reporting templates that explicitly include room1 vs room2-6 aggregates.
- Document the pretrain vs random protocol in `docs/EXPERIMENT_TRACKING.md`.
- Add export verification checklist for foundation and LoRA models.

## References
- Tartan IMU: A Light Foundation Model for Inertial Positioning in Robotics (CVPR 2025)
- LoRA: Low-Rank Adaptation of Large Language Models (arXiv:2106.09685)
