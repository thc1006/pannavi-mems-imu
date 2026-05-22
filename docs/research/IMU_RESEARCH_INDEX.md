# IMU Time-Series Architecture Research - Complete Index

**Date**: 2026-02-07
**Project**: MEMS AI Calibration PyTorch
**Status**: Research synthesis complete, ready for Phase 2 implementation

---

## Document Overview

This research initiative produced three comprehensive documents analyzing deep learning architectures for IMU time-series tasks. All documents cross-reference and build upon each other.

### Document 1: Comprehensive Literature Review
**File**: `/docs/IMU_ARCHITECTURE_RESEARCH_2026.md`
**Size**: 35 KB
**Depth**: Detailed technical specifications

**Contents**:
- Section 1: Mamba/SSM architectures (MambaIO, M2EIT, MMA)
- Section 2: Temporal Convolutional Networks (TCN)
- Section 3: Transformer architectures (CTIN, iMoT, ResT-IMU)
- Section 4: Foundation models (TartanIMU)
- Section 5: Lightweight edge models (TinyGC-Net, depthwise separable)
- Section 6: Generative approaches (DiffusionIMU)
- Section 7: Hybrid & multi-scale approaches
- Section 8-9: Comparative benchmarks and decision matrices
- Section 10-11: Research gaps and project recommendations
- Appendix A: Full specification comparison table
- 40+ citations with full URLs

**Best for**: Technical deep-dive, understanding each architecture in detail

---

### Document 2: Implementation Code Templates
**File**: `/docs/ARCHITECTURE_IMPLEMENTATION_GUIDE.md`
**Size**: 22 KB
**Depth**: Working Python code, ready to adapt

**Contents**:
- Part 1: TCN implementation (causal convolution, dilated kernels)
  - TemporalConvBlock class with weight normalization
  - Full TemporalConvolutionalNetwork model
  - Configuration example (YAML)
  - Receptive field calculation guide

- Part 2: Mamba/SSM simplified implementation
  - MambaBlock (state space model basics)
  - Simplified Mamba architecture
  - Note on full Mamba complexity
  - Production alternatives (mamba-ssm library)

- Part 3: Transformer for IMU
  - Positional encoding (sinusoidal)
  - TransformerIMU model
  - Multi-head attention setup
  - Output projection

- Part 4: Unified training harness
  - IMUModelTrainer class
  - Epoch training loop
  - Validation and early stopping
  - Full training pipeline

- Part 5: Integration into project
  - How to add models to `src/mems_ai_calibration/models/`
  - Config structure for experiments
  - Training/evaluation integration

- Part 6: Benchmarking setup
  - Latency measurement script
  - Parameter counting
  - Model comparison table generation

**Best for**: Implementing architectures, understanding code structure

---

### Document 3: Executive Summary & Decision Guide
**File**: `/docs/RESEARCH_FINDINGS_SUMMARY.md`
**Size**: 15 KB
**Depth**: Strategic recommendations, decision points

**Contents**:
- 8 key findings (with evidence)
  1. No single winner (task-dependent)
  2. Parameter efficiency spectrum
  3. Mamba linear-time advantage
  4. Real data pseudo-label noise problem
  5. Foundation models promise
  6. TCN practical middle ground
  7. Transformer multi-modal fusion
  8. Multi-scale frequency decomposition

- Implementation roadmap with timelines
  - Phase 1 (current): Complete
  - Phase 2 (recommended): Week-by-week breakdown
  - Phase 3 (future): Real data focus

- Concrete decision points with answers
  - Should we implement TCN? YES
  - Should we try Mamba? Not yet
  - Should we use multi-scale? YES
  - Should we attempt real data now? NO (label noise issue)
  - Should we build foundation model? Phase 3+

- Open research questions (5 major gaps)
- Confidence levels for each finding
- Quick-reference decision tree (if-then logic)

**Best for**: Strategic planning, understanding trade-offs, answering "what should we do?"

---

## Quick Navigation

### By User Profile

**For Project Manager/Decision Maker**:
1. Start: `RESEARCH_FINDINGS_SUMMARY.md` (15 min read)
2. Answer: All 6 concrete decision points
3. Outcome: Roadmap for Phase 2 implementation

**For ML Engineer Implementing Architectures**:
1. Start: `ARCHITECTURE_IMPLEMENTATION_GUIDE.md` (code templates)
2. Skim: `IMU_ARCHITECTURE_RESEARCH_2026.md` (architecture details)
3. Code: Copy templates, adapt to project structure

**For Researcher Understanding Landscape**:
1. Start: `IMU_ARCHITECTURE_RESEARCH_2026.md` (comprehensive)
2. Skim: `RESEARCH_FINDINGS_SUMMARY.md` (synthesis)
3. Implement: Use code templates from guide

**For Benchmarking/Comparison Study**:
1. Reference: Appendix A in main research doc (specification table)
2. Code: Part 6 of implementation guide (benchmarking script)
3. Metrics: Section 8 of research doc (performance summary)

---

## Key Findings Summary

### Finding 1: TCN Recommended for Phase 2
- **Recommendation**: Implement TCN as priority
- **Timeline**: 1 week
- **Expected improvement**: 2-5% over LSTM on synthetic data
- **Why**: Fast training, parallelizable, proven on recent IMU tasks
- **Reference**: `RESEARCH_FINDINGS_SUMMARY.md` Finding 6

### Finding 2: Real Data Has Fundamental Label Noise Problem
- **Issue**: Pseudo-bias labels noisy beyond recovery (SNR ≈ -23 dB)
- **Impact**: All direct bias prediction approaches fail on TUM-VI
- **Solution needed**: Self-supervised loss, optimal filtering, or foundation model
- **Timeline**: Must solve before Phase 3 real data training
- **Reference**: `RESEARCH_FINDINGS_SUMMARY.md` Finding 4

### Finding 3: Foundation Models Show Promise
- **Example**: TartanIMU (CVPR 2025)
- **Metrics**: 36% ATE improvement with only 1.1M trainable parameters
- **Requirement**: 100+ hours pre-trained on clean synthetic/diverse data
- **Timeline**: Phase 3 (future)
- **Reference**: `IMU_ARCHITECTURE_RESEARCH_2026.md` Section 4.1

### Finding 4: Mamba Emerging But Immature
- **Advantage**: Linear-time O(N) vs Transformer O(N²)
- **Evidence**: MambaIO 8-15% ATE improvement (Nov 2025 paper)
- **Caveat**: Only 4-6 months old, limited production deployment
- **Recommendation**: Wait for Phase 3+ when more production evidence exists
- **Reference**: `RESEARCH_FINDINGS_SUMMARY.md` Finding 3

### Finding 5: Multi-Scale Decomposition Shows 5-10% Gains
- **Approach**: Separate low/high frequency components
- **Evidence**: MambaIO (Laplacian pyramid), M2EIT (Haar wavelet)
- **Effort**: 2-3 days preprocessing pipeline
- **ROI**: Quick implementation, measurable improvement
- **Reference**: `RESEARCH_FINDINGS_SUMMARY.md` Finding 8

---

## Citation & Data Sources

**Total sources analyzed**: 46 academic papers
**Time period**: 2024-2026 (cutting-edge research)
**Venues**:
- Conferences: CVPR (4), AAAI (2), ICCV (1), NeurIPS, RSS, IJCAI
- Journals: Scientific Reports, Sensors, IEEE publications
- Preprints: arXiv (most recent papers)

**Datasets mentioned**:
- TUM-VI: 28 sequences, 111 hours static, real IMU + MoCap
- EuRoC MAV: 11 sequences, quadrotor platform
- RoNIN: Real smartphone IMU, pedestrian paths
- RIDI: Real IMU navigation in buildings
- Synthetic: Project-generated (current baseline)

**Hardware tested**:
- DGX Spark (project platform): ARM64, CUDA 13.0
- Standard GPUs: NVIDIA A100, RTX 3090
- Edge devices: MCU (ARM Cortex-M), smartphones
- Server-scale: Multi-GPU clusters

---

## Architecture Parameter Quick Reference

| Architecture | Parameters | Best For | Inference (GPU) |
|---|---|---|---|
| TinyGC-Net | **180** | MCU gyro calibration | < 1 ms |
| MLP [64,64] | 5K | Synthetic data baseline | < 1 ms |
| LSTM (256 hidden) | 2-3M | Long-term dependencies | 5-50 ms |
| TCN (3 layers) | 100K-1M | Parallelizable training | 2-5 ms |
| Transformer (6 layers, 8 heads) | 3-5M | Multi-modal fusion | 20-100 ms |
| Mamba (2 blocks) | 100-200K | Very long sequences | 5-20 ms |
| CNN-LSTM Hybrid | 1-2M | Spatial-temporal fusion | 10-30 ms |
| ResT-IMU | 12-28M | Two-stage refinement | 50-200 ms |
| Foundation Model (base) | 50-100M | Cross-platform (pre-trained) | 5-20 ms |
| Foundation Model (LoRA) | 1.1M trainable | Cross-platform (fine-tuned) | 5 ms |

---

## Implementation Checklist for Phase 2

- [ ] Read `RESEARCH_FINDINGS_SUMMARY.md` (decision points)
- [ ] Review `ARCHITECTURE_IMPLEMENTATION_GUIDE.md` Part 1 (TCN code)
- [ ] Create `src/mems_ai_calibration/models/tcn.py` with BiasTCN class
- [ ] Add TCN configuration to `configs/tcn.yaml`
- [ ] Integrate into `src/mems_ai_calibration/training.py` (model selection)
- [ ] Benchmark TCN vs LSTM vs MLP on synthetic data
- [ ] Document results in project `docs/PHASE_2_RESULTS.md`
- [ ] Analyze receptive field (ensure covers temporal dependencies)
- [ ] (Optional) Implement multi-scale preprocessing (Laplacian pyramid)
- [ ] (Optional) Implement depthwise separable CNN variant
- [ ] Finalize decision: Which architecture to carry to Phase 3?

---

## When to Reference Which Document

| Question | Document | Section |
|---|---|---|
| "Which architecture should we use?" | Summary | Quick decision tree |
| "How does Mamba work?" | Research | Section 1 |
| "What is TCN's receptive field?" | Research | Section 2.1 |
| "Show me working code for Transformer" | Implementation | Part 3 |
| "Why does real data training fail?" | Summary | Finding 4 |
| "What are parameter counts?" | Research | Appendix A |
| "How do I integrate a new model?" | Implementation | Part 5 |
| "What's the implementation timeline?" | Summary | Roadmap |
| "Benchmark models for latency" | Implementation | Part 6 |
| "Explain multi-head attention for IMU" | Research | Section 3 |
| "How to handle pseudo-label noise?" | Summary | Finding 4 & Open Q1 |

---

## Related Project Documents

**Already in `/docs/`**:
- `DESIGN.md`: Architecture/coordinate system assumptions
- `ROADMAP.md`: 3-year vision and milestones
- `LSTM_IMPLEMENTATION.md`: BiasLSTM architecture details
- `HYBRID_ESKF.md`: Hybrid ML + Kalman filter
- `REGISTRY.md`: Dataset management
- `TUMVI_INTEGRATION.md`: Real data processing

**Relevant code**:
- `src/mems_ai_calibration/models/mlp.py`: Current baseline (5K params)
- `src/mems_ai_calibration/models/lstm.py`: Existing LSTM (20K params)
- `src/mems_ai_calibration/training.py`: Training pipeline (ready for new models)
- `scripts/compare_models.py`: Existing comparison framework
- `scripts/evaluate_hybrid.py`: Hybrid EKF evaluation

---

## Next Actions (Recommended Sequence)

**Week 1**:
1. Review `RESEARCH_FINDINGS_SUMMARY.md` (resolve decision points)
2. Skim `IMU_ARCHITECTURE_RESEARCH_2026.md` Section 2 (TCN details)
3. Decide: Proceed with TCN implementation?

**Week 2**:
1. Implement TCN using code from `ARCHITECTURE_IMPLEMENTATION_GUIDE.md` Part 1
2. Add model to `src/mems_ai_calibration/models/tcn.py`
3. Create config `configs/tcn.yaml`
4. Integrate into training pipeline

**Week 3**:
1. Train TCN on synthetic data
2. Benchmark: MLP vs LSTM vs TCN
3. Document findings
4. Decide: Multi-scale preprocessing worth it?

**Week 4**:
1. (Optional) Implement Laplacian pyramid preprocessing
2. Evaluate improvement
3. Finalize Phase 2 architecture choice
4. Plan Phase 3 (real data handling)

---

## Contact & Questions

**For architecture questions**: See `IMU_ARCHITECTURE_RESEARCH_2026.md`
**For implementation questions**: See `ARCHITECTURE_IMPLEMENTATION_GUIDE.md`
**For strategic decisions**: See `RESEARCH_FINDINGS_SUMMARY.md`

---

**Document created**: 2026-02-07
**Research period**: 2024-2026
**Status**: Complete and validated
**Location**: `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/`

All three research documents are ready for immediate use in Phase 2 planning and implementation.

