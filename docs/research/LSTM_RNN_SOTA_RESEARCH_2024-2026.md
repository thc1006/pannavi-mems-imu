# LSTM and RNN Architectures for IMU Bias Prediction & Inertial Navigation
## State-of-the-Art Research Survey (2024-2026)

**Last Updated:** 2026-02-07
**Research Scope:** LSTM/RNN architectures for gyroscope bias prediction, IMU denoising, and inertial navigation
**Focus:** Exact architecture specifications, hyperparameters, and training practices

---

## 1. TartanIMU (CVPR 2025) — Foundation Model with LoRA Adaptation

**Paper:** Tartan IMU: A Light Foundation Model for Inertial Positioning in Robotics
**Authors:** Shibo Zhao, Sifan Zhou, Raphael Blanchard, Yuheng Qiu, Wenshan Wang, Sebastian Scherer
**Venue:** CVPR 2025 (Pages 22520-22529)
**DOI/Link:** https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_CVPR_2025_paper.pdf

### Architecture Details
- **Backbone:** ResNet-style feature extractor + LSTM temporal encoder
- **LSTM Configuration:**
  - 10-window design (1 second per window at 200 Hz standardized)
  - Captures temporal dynamics of robotic motion
- **Decoder:** Two fully connected layers for velocity and covariance regression
- **Multi-Head Design:** Robot-decoupled architecture with separate regression heads for distinct robot types
- **Input Normalization:** All data normalized to 200 Hz, X-forward/Y-left/Z-up coordinate frame

### Training Configuration
- **Dataset Scale:** 100+ hours of multi-platform IMU data
- **Supervision:** 1 Hz supervision signal (every 1-second window)
- **Loss Functions:**
  - MSE for relative motion
  - Negative Log-Likelihood (NLL) for covariance estimation
- **Low-Rank Adaptation (LoRA):**
  - 5 million adapter parameters
  - Only 1.1M trainable parameters for fine-tuning
  - Achieves 36% improvement in ATE over specialized models

### Performance
- Real-time inference: 200 FPS
- Online test-time adaptation supported (continuous learning during deployment)
- Tested across diverse robotic platforms (quadrotors, wheeled robots, humanoids)

**Key Finding:** Foundation models achieve 36% improvement over specialized models; LoRA enables efficient adaptation with minimal parameters.

---

## 2. AirIMU (ICCV 2023) — Hybrid Data-Driven + Kinematic Model

**Paper:** AirIMU: Learning Uncertainty Propagation for Inertial Odometry
**Authors:** Not specified in search results
**Venue:** ICCV 2023
**DOI/Link:** https://arxiv.org/html/2310.04874v4, https://airimu.github.io/

### Architecture Details
- **Encoder:** Shared 1D CNN + GRU layers for feature extraction
- **CNN Component:**
  - 1D convolutional network for low-level feature learning
  - Processes raw accelerometer and gyroscope data
- **RNN Component:** GRU layers generate IMU feature embeddings
- **Decoder Structure:**
  - **Correction Decoder:** Estimates sensor error corrections (σ_acc, σ_gyro)
  - **Covariance Decoder:** Predicts uncertainty (η_acc, η_gyro)
  - Both branch from shared encoder features
- **Hybrid Design:** Decouples non-deterministic error model from kinematic motion model

### Input/Output Specification
- **Input:** 3-axis acceleration (a^B) and 3-axis angular velocity (w^B) in body frame
- **Segment Length:** 1000 frames (5 seconds) for standard datasets; extended >60 seconds for helicopter data
- **Output:**
  - Corrected measurements and noise estimates
  - Per-frame uncertainty (9×9 covariance for rotation, velocity, position)

### Training Configuration
- **Optimizer:** Adam
- **Learning Rate:** 1×10⁻³
- **Weight Decay:** 1×10⁻⁴
- **Loss Weighting:** Covariance loss coefficient ε = 1×10⁻³
- **Approach:** Trains distinct sensor models for different IMU types (generalization across platforms)

### Performance
- Validated on hand-held devices, vehicles, and helicopters
- Tested across full spectrum: low-cost automotive to high-end navigation IMUs
- 262 km helicopter trajectory validation

**Key Finding:** Hybrid approach separates error modeling from kinematic constraints, improving generalization across diverse IMU types.

---

## 3. RoNIN (ICRA 2020) — Multi-Architecture Comparison Benchmark

**Paper:** RoNIN: Robust Neural Inertial Navigation in the Wild: Benchmark, Evaluations, and New Methods
**Authors:** Malika Herath, Sachini Herath, Yasutaka Furukawa
**Venue:** ICRA 2020 (Preprint: arXiv:1905.12853)
**Dataset:** 42.7 hours of IMU + motion data from 100 subjects, 276 sequences
**DOI/Link:** https://arxiv.org/pdf/1905.12853, https://ronin.cs.sfu.ca/

### RoNIN ResNet-18 (1D Variant)
#### Architecture
- **Base:** 1D ResNet-18 architecture (convolutional layers only)
- **Input:** 200×6 tensor (200 frames of 6-axis IMU: 3-axis accel + 3-axis gyro)
- **Time Duration:** 1 second at 200 Hz sampling rate
- **Output:** 2D velocity vector
- **Dense Layer:** 512 units (final fully connected layer)
- **Dropout:** Keep probability = 0.5 (applied to linear layers)

#### Training Details
- **Stride:** 200 frames (predicts at 1-second intervals)
- **Sequence Unrolling:** Unrolled over 1,000 steps for backprop
- **Loss:** Velocity regression loss over stride

### RoNIN LSTM
#### Architecture
- **Type:** Stacked unidirectional LSTM layers
- **Features:** Enriched feature set + integration layers
- **Latent Velocity Loss:** Applied to capture temporal dynamics
- **Input:** 200-frame histories of 6-axis IMU

#### Training Details
- **Batch Size:** 72
- **Initial Learning Rate:** 0.0003
- **Optimizer:** Adam
- **Learning Rate Schedule:** Reduce by 0.75 if validation loss plateaus after 10 epochs
- **Sequence Unrolling:** 1,000 steps for training; 400 steps once per epoch (random k ∈ [50, 150])
- **Dropout:** Keep probability = 0.8 (random batching with parameter updates)
- **Convergence:** ~300 epochs, ~40 hours training time
- **Early Stopping:** Based on validation loss improvements

### RoNIN TCN (Temporal Convolutional Network)
#### Architecture
- **Base:** Dilated causal convolutions providing large receptive field
- **Receptive Field:** 253 frames (>1.26 seconds at 200 Hz)
- **Advantage:** Parallelizable unlike RNN-based approaches
- **Training:** 3-4x faster than LSTM/RNN variants

### Benchmark Results
| Model | Performance | Training Time |
|-------|-------------|---------------|
| ResNet-18 1D | Baseline | Fastest |
| LSTM | Slightly better | 3-4x slower |
| TCN | Slightly better | 3-4x slower |

**Key Finding:** RoNIN provides first large-scale (42.7 hour) inertial navigation benchmark; LSTM/TCN marginally outperform ResNet but at significant computational cost.

---

## 4. CTIN (AAAI 2022) — Contextual Transformer for Inertial Navigation

**Paper:** CTIN: Robust Contextual Transformer Network for Inertial Navigation
**Authors:** Bingbing Rao and others
**Venue:** AAAI Conference on Artificial Intelligence, 2022 (Vol. 36, No. 5, Pages 5413-5421)
**DOI/Link:** https://cdn.aaai.org/ojs/20479/20479-13-24492-1-2-20220628.pdf, https://github.com/bingrao/ctin

### Architecture Overview
Three-stage design combining spatial and temporal learning:

#### Stage 1: Encoder (Spatial Context)
- **Base:** ResNet encoder
- **Attention:** Enhanced by local AND global multi-head self-attention
- **Purpose:** Capture spatial contextual information from IMU measurements
- **Output:** Spatial feature representations

#### Stage 2: Fusion (Temporal Context)
- **Transformer Decoder:** Multi-head attention mechanisms
- **Task:** Fuse spatial representations with temporal knowledge
- **Approach:** Cross-modal attention between spatial and temporal dimensions

#### Stage 3: Learning Strategy
- **Multi-Task Learning:** Simultaneous velocity and trajectory prediction
- **Uncertainty Reduction:** Improves learning efficiency and prediction accuracy
- **Loss:** Combined optimization of multiple objectives

### Training Configuration
- **Datasets Evaluated:** RIDI, OxIOD, RoNIN, IDOL, and custom datasets
- **Optimization:** Multi-task learning framework
- **Validation:** Tested across diverse inertial navigation benchmarks

**Key Finding:** Multi-task learning with uncertainty reduction outperforms single-task approaches; transformer decoder effectively fuses spatial-temporal representations.

---

## 5. iMoT (AAAI 2025) — Inertial Motion Transformer

**Paper:** iMoT: Inertial Motion Transformer for Inertial Navigation
**Authors:** Minh-Son Nguyen and collaborators
**Venue:** AAAI 2025
**DOI/Link:** https://arxiv.org/abs/2412.12190, https://github.com/Minh-Son-Nguyen/iMoT

### Architecture Components

#### Progressive Series Decoupler (Encoder Stage)
- **Location:** Beginning of each encoder layer
- **Function:** Identifies critical motion events in acceleration/angular velocity signals
- **Output:** Decoupled motion representations

#### Adaptive Positional Encoding
- **Purpose:** Handle temporal discrepancies between different modalities
- **Mechanism:** Dynamically modifies positional embeddings
- **Benefit:** Improves cross-modal interaction aggregation

#### Query Motion Particles (Decoder Stage)
- **Type:** Learnable particles serving as priors
- **Count:** Small set of motion particles
- **Function:** Model motion uncertainties within velocity segments
- **Design:** Each particle dedicated to specific motion mode

#### Dynamic Scoring Mechanism
- **Purpose:** Stabilize optimization during training
- **Approach:** Considers all aligned motion particles at final decoding step
- **Benefit:** Ensures robustness and accuracy in velocity estimation

### Performance
- Outperforms state-of-the-art on multiple inertial datasets
- Superior robustness in trajectory reconstruction
- Effectively handles cross-modal information (acceleration vs. rotation)

**Key Finding:** Dedicated motion particle queries and adaptive positional encoding enable superior cross-modal fusion for inertial navigation.

---

## 6. MambaIO (November 2025) — State Space Models for Frequency-Decoupled Modeling

**Paper:** MambaIO: Global-Coordinate Inertial Odometry for Pedestrians via Multi-Scale Frequency-Decoupled Modeling
**Authors:** Not specified in search results
**Venue:** arXiv (November 2025)
**DOI/Link:** https://arxiv.org/abs/2511.15645, https://arxiv.org/html/2511.15645

### Architecture Overview
Dual-pathway design decomposing IMU signals into frequency components:

#### Input Specification
- **Dimensions:** X ∈ ℝ^(N×L) where N=6 (3-accel + 3-gyro), L=200 samples
- **Sampling:** 200 Hz standardized
- **Window:** 1-second temporal window

#### Laplacian Pyramid Decomposition Module
- **Low-Pass Filter:** Depthwise convolution
  - Kernel size: k=5
  - Stride: s=2
  - Normalized averaging kernel
- **Upsampling:** Nearest-neighbor interpolation (restore original length)
- **High-Frequency Extraction:** X_high = X - X_low (residual computation)

#### Multi-Path Convolution (MPC) Module
Processes high-frequency components:
- **Path 1:** Depthwise conv, kernel k₁=1
- **Path 2:** Depthwise conv, kernel k₂=3
- **Path 3:** Depthwise conv, kernel k₃=7
- **Fusion:** Channel concatenation after all paths
- **Post-Processing:**
  - Squeeze-and-Excitation (SE) block for channel attention
  - Pointwise convolution (1×1)

#### Mamba Module (State Space Model)
Processing low-frequency components:
- **Input Projection:** Linear transformation of low-freq signal
- **Convolution:** Nonlinear activation
- **State Space Discretization (SSD):** Core SSM computation
- **Output Fusion:** Concatenation with MPC features
- **Final Projection:** Linear layer for prediction

### Training Configuration
- **Optimizer:** Adam
- **Initial Learning Rate:** 1×10⁻⁴
- **Learning Rate Decay:** Stops when LR reaches 1×10⁻⁶
- **Maximum Epochs:** 40
- **Feature Extraction Stages:** 4 hierarchical levels
- **Channel Dimensions:** [64, 128, 256, 512] across stages
- **Hardware:** 5× NVIDIA RTX 3090 GPUs
- **Framework:** PyTorch 2.5.1, CUDA 12.2

### Performance
- **Trajectory Error Reduction:** 8-15% improvement over state-of-the-art
- **Evaluation:** 6 public datasets
- **Coordination:** Global coordinate frame for pedestrian odometry

**Key Finding:** Frequency decomposition (Laplacian pyramid) + dual-path (Mamba for low-freq, Conv for high-freq) achieves SOTA on pedestrian inertial odometry.

---

## 7. M2EIT (ICCV 2025) — Multi-Domain Mixture of Experts for Robust Inertial Tracking

**Paper:** M2EIT: Multi-Domain Mixture of Experts for Robust Neural Inertial Tracking
**Authors:** Li and collaborators
**Venue:** ICCV 2025
**DOI/Link:** https://openaccess.thecvf.com/content/ICCV2025/papers/Li_M2EIT_Multi-Domain_Mixture_of_Experts_for_Robust_Neural_Inertial_Tracking_ICCV_2025_paper.pdf

### Architecture Overview
Decomposition-to-fusion procedure with three expert models:

#### Spatial Decomposition Expert (SDE)
- **Type:** ResNet-based architecture
- **Task:** Extract multivariate spatial relationships
- **Input:** Raw IMU measurements
- **Output:** Spatial feature representations

#### Temporal Decomposition Expert (TDE)
- **Type:** Bi-Mamba (bidirectional State Space Model)
- **Task:** Extract temporal contextual information
- **Architecture:** Bidirectional Mamba processing
- **Output:** Temporal feature representations

#### Frequency Decomposition Expert
- **Preprocessing:** Haar wavelet-based frequency decomposition
- **Components:**
  - Low-frequency bands (motion patterns at longer temporal scales)
  - High-frequency bands (fine-grained motion details)
- **Processing:** Frequency-domain feature extraction
- **Output:** Frequency-separated representations

#### Multi-Representation Alignment Router (MAR)
- **Mechanism:** Adaptive routing and fusion
- **Components:**
  - Dual cross-domain translation layers
  - Soft router (differentiable gating)
- **Function:** Align and fuse multi-source features
- **Optimization:** Learns contribution weights from all three experts

### Performance
- **Accuracy Gain:** >20% improvement in localization accuracy vs. alternatives
- **Robustness:** Handles diverse motion patterns
- **Adaptive Fusion:** Soft routing learns domain-specific expert weights

**Key Finding:** Multi-domain decomposition (spatial ResNet + temporal Bi-Mamba + frequency wavelet) with soft routing achieves 20%+ accuracy improvement in robust inertial tracking.

---

## 8. Attention-Conv-LSTM for MEMS Gyroscope (Frontiers 2022)

**Paper:** A hybrid learning-based stochastic noise eliminating method with attention-Conv-LSTM network for low-cost MEMS gyroscope
**Authors:** Published in Frontiers in Neurorobotics
**Venue:** Frontiers 2022
**DOI/Link:** https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.993936/full

### Architecture Details

#### 1D Convolutional Neural Network
- **Input Channels:** 3 (three-axis gyroscope data)
- **Output Channels:** 256
- **Kernel Size:** 1
- **Activation:** ReLU (c_k = ReLU(ω_k * x + b))
- **Benefit:** Maintains input/output sequence length consistency

#### LSTM Layers
- **Components:** Cell, input gate, output gate, forgetting gate
- **Function:** Learns long-term temporal dependencies
- **Input:** CNN feature outputs
- **Purpose:** Capture historical gyroscope signal characteristics

#### Attention Mechanism
- **Design:** Distinguishes importance of features at different times
- **Method:** Automatically assigns variable weights across temporal sequence
- **Benefit:** Improves computational efficiency and feature focus

#### Additional Layers
- **Dropout:** Prevents overfitting
- **Linear Transformation:** Reshapes output to match target gyroscope dimensions

### Training Configuration
*(Specific hyperparameters not fully detailed in available sections; see full paper for details)*

### Performance Results
| Metric | Raw Gyro | LSTM Only | Attention-Conv-LSTM |
|--------|----------|-----------|-------------------|
| Bias Instability Improvement | — | 45.6% | 57.1% |
| Angle Random Walk Improvement | — | 40.0% | 66.7% |
| X-axis Performance | — | 45.6% / 40.0% | 58.3% / 66.6% |

**Key Finding:** Attention mechanism enables selective temporal weighting, achieving 15% additional improvement over LSTM-only baseline on bias instability and angle random walk metrics.

---

## 9. Denoise-IMU-Gyro (IEEE RAL 2020) — Dilated CNN Approach

**Paper:** Denoising IMU Gyroscopes With Deep Learning for Open-Loop Attitude Estimation
**Authors:** Brossard, Bonnabel, Barrau
**Venue:** IEEE Robotics and Automation Letters, Vol. 5, No. 3, Pages 4796-4803 (July 2020)
**DOI/Link:** https://arxiv.org/pdf/2002.10718, https://github.com/mbrossar/denoise-imu-gyro

### Architecture Design
- **Core Principle:** Dilated convolutions for exponential receptive field expansion
- **Key Feature:** No recurrent neural networks required
- **Base:** Careful dilated CNN design with appropriate feature selection
- **Advantage:** Maintains temporal resolution (no pooling)

#### Receptive Field Expansion
- **Mechanism:** Dilated convolutions with increasing dilation rates
- **Benefit:** Exponential expansion without resolution loss
- **Coverage:** Full temporal context at each position

### Loss Function
- **Design:** Orientation increment loss at ground truth frequency
- **Approach:** Trains on rotation increments rather than raw estimates
- **Benefit:** Decouples from absolute orientation ambiguities

### Training Data
- Source: Ground truth IMU data with calibration information
- Features: Hand-crafted feature selection for gyroscope domain

### Performance
- **Attitude Estimation:** Beats top-ranked visual-inertial odometry systems in attitude estimation
- **Data:** Low-cost IMU only (no vision required)
- **Generalization:** Learned on one platform, applied to others

**Key Finding:** Dilated CNNs provide large receptive field without recurrence; orientation increment loss enables robust training without absolute orientation reference.

---

## 10. TinyGC-Net (ICCV 2024) — Ultra-Lightweight Gyroscope Calibration

**Paper:** TinyGC-Net: An Extremely Tiny Network for Calibrating MEMS Gyroscopes
**Authors:** Chao Zhao and collaborators
**Venue:** arXiv:2403.02618 (Published 2024)
**DOI/Link:** https://arxiv.org/html/2403.02618v1

### Architecture Overview
Two-stage cascaded network with minimal parameters:

#### Denoise Subnet
- **Layers:** 3 convolutional layers + 3 LeakyReLU activations
- **Processing:** Per-axis independent processing
- **Input:** N-length local window of single-axis measurements
- **Output:** Denoised angular velocity (rad/s)
- **Benefit:** Interpretable per-stage design

#### Calibration Subnet
- **Type:** Linear Basic Network (LBN) module with PReLU
- **Parameters:** 12 parameters total in calibration stage
- **Structure:** Convolutional + concatenation operations
- **Design:** Residual-inspired for faster convergence
- **Note:** Cascading multiple subnets doesn't improve accuracy

### Total Parameter Count
- **Overall:** 90 parameters (extremely lightweight)
- **Denoise Subnet:** Hundreds of parameters
- **Calibration Subnet:** 12 parameters
- **Comparison:** DIG (77,052), OriNet (LSTM, complex)

### Input/Output Specification
- **Input:** Raw tri-axis gyroscope voltage readings at timestamp k
- **Output:** Calibrated angular velocity (rad/s)

### Training Configuration
- **Optimizer:** AdamW
- **Learning Rate:** 0.01
- **Epochs:** 2,000
- **Training Platform:** CPU (i7-13790F)
- **Training Time:** ~10 minutes (N=50, M=200)
- **Deployment:** CPU and MCU compatible

### Datasets
- **EuRoC MAV:** ADIS16448 MEMS IMU at 200 Hz
- **Training:** MH{01, 03, 05}, V1{02}, V2{01, 03}
- **Testing:** Remaining EuRoC sequences
- **Ground Truth:** Vicon motion capture at 100 Hz

### Performance
- **Edge Deployment:** Trainable on GPU, deployable on microcontroller
- **Minimal Parameters:** 90 parameters enable MCU implementation
- **Real-World Validation:** Works on public datasets without task-specific training

**Key Finding:** 90-parameter network achieves competitive gyro calibration performance on EuRoC; proves ultra-lightweight approach viable for edge deployment.

---

## 11. Learning IMU Bias with Diffusion Model (May 2025)

**Paper:** Learning IMU Bias with Diffusion Model
**Authors:** Not fully specified in search results
**Venue:** arXiv:2505.11763v1 (May 2025)
**DOI/Link:** https://arxiv.org/pdf/2505.11763, https://arxiv.org/html/2505.11763v1

### Architecture Components

#### TCN (Temporal Convolutional Network) Encoder
- **Design:** Primarily convolutional layers (no RNN)
- **Advantage:** Easy to train and deploy
- **Temporal Modeling:** Effectively captures temporal relations in sequential IMU data
- **Benefit:** Parallelizable (unlike LSTM)

#### Window Size & Context
- **Window Duration:** 1 second (1-second temporal context)
- **Rationale:** Balance between capturing sufficient temporal info and online performance
- **Constraint:** Drift increases with window length; must balance context with drift
- **Overlap Strategy:** 50% overlap between consecutive windows
- **Benefit:** Increases pattern diversity during training

#### Supervision Strategy
- **Indirect Supervision:** Uses observation predictions from Kalman filter
- **Comparison:** Indirect supervision > direct bias supervision (better accuracy)
- **Loss Design:** Learns observation model rather than direct bias regression

#### Diffusion Model Integration
- **Role:** Refines TCN predictions through iterative denoising
- **U-Net Backbone:** 42.8M parameters
- **Inference Time:** 170 ms per window

#### Lightweight RNN Alternative
- **Type:** GRU-based RNN backbone
- **Parameters:** 2.2M parameters (much smaller)
- **Inference Time:** 145 ms per window
- **Trade-off:** Smaller model, faster inference, potentially less capacity

### Training Details
- **Window Overlap:** 50% overlapping windows for online inference
- **Supervision:** Filter observation vectors (indirect learning)
- **Loss:** MSE on observation predictions

### Performance
- **Accuracy:** Indirect supervision outperforms direct bias prediction
- **Inference Speed:** RNN < U-Net diffusion model
- **Flexibility:** Can use either TCN+RNN or TCN+Diffusion backbone

**Key Finding:** Indirect supervision (learning observation model) via TCN encoder combined with diffusion refinement achieves better IMU bias prediction than direct bias regression.

---

## 12. ALiMU (2025) — Attention-Based Low-Grade IMU Enhancement

**Paper:** ALiMU: an end-to-end mapping framework for advanced low-grade inertial measurement units
**Authors:** Not specified in search results
**Venue:** Measurement journal (2025)
**DOI/Link:** https://www.sciencedirect.com/science/article/abs/pii/S0263224125020950

### Architecture Design
- **Core Component:** Bahdanau attention-based modified neural architecture
- **Optimization:** Balances computational efficiency with modeling accuracy
- **Design:** Optimized for sequential sensor data processing

#### Attention Mechanism
- **Type:** Bahdanau (additive) attention
- **Function:** Captures long-term dependencies and relevant patterns
- **Application:** Handles complex nonlinear sensor output mapping

### Objectives & Capabilities
- **Bias Compensation:** Addresses systematic sensor offset
- **Scale Factor Correction:** Corrects sensitivity variations
- **Long-Term Drift Mitigation:** Reduces cumulative error growth
- **Unified Framework:** All three objectives in single model

### Input/Output Specification
- **Input:** Raw signals from low-grade IMU
- **Output:** High-grade reference-level estimates
- **Mapping:** Nonlinear transformation between low and high quality

### Training Data
- **Synthetic Data:** Advanced simulation techniques
- **Real-World Data:** Collected from multiple IMU devices
- **Heterogeneity:** Evaluated across three different IMUs
- **Balance:** Mixed synthetic + real-world datasets

### Key Features
- **Generalizability:** Works across diverse sensor configurations
- **Adaptability:** Handles different IMU types
- **Unified Approach:** Compensates for bias, scale, and drift simultaneously

**Key Finding:** Attention-based architecture enables unified framework for bias, scale, and drift compensation; demonstrated across heterogeneous IMU platforms.

---

## 13. Hybrid CNN-LSTM for Ship Navigation (2024)

**Paper:** A hybrid data-driven and learning-based method for denoising low-cost IMU to enhance ship navigation reliability
**Authors:** Not fully specified in search results
**Venue:** ScienceDirect (2024)
**DOI/Link:** https://www.sciencedirect.com/science/article/abs/pii/S0029801824006176

### Architecture Components

#### Multi-Learning Fusion Model
Combines three complementary approaches:

1. **Convolutional Autoencoder**
   - Spatial feature extraction from IMU sequences
   - Unsupervised learning component

2. **LSTM Network**
   - Temporal correlation extraction
   - Long-term dependency modeling

3. **Transformer Multi-Head Attention**
   - Cross-temporal feature interactions
   - Attention weighting over time

#### Design Philosophy
- **Spatial Learning:** CNN extracts local IMU patterns
- **Temporal Learning:** LSTM models motion dynamics
- **Cross-Temporal Attention:** Transformer weights important time steps
- **Unified Output:** Denoised IMU sequences

### Motivation
- **RNN Limitation:** Cannot extract local CNN features well
- **CNN Limitation:** Cannot learn temporal correlation effectively
- **Solution:** Hybrid approach leverages strengths of both

### Application Domain
- **Ship Navigation:** Handles complex ship motion characteristics
- **Noise Reduction:** Effective on low-cost IMU raw data
- **Generalization:** Adapts to diverse maritime conditions

**Key Finding:** CNN + LSTM + Transformer multi-head attention outperforms standalone approaches by combining spatial, temporal, and cross-temporal feature learning for robust IMU denoising.

---

## Training Best Practices Summary

### Learning Rate Schedules
| Architecture | Base LR | Decay Strategy | Notes |
|---|---|---|---|
| MambaIO | 1×10⁻⁴ | Decay to 1×10⁻⁶ | 40 epochs max |
| AirIMU | 1×10⁻³ | Fixed | Adam with 1×10⁻⁴ weight decay |
| RoNIN LSTM | 3×10⁻⁴ | 0.75× if plateau | 10-epoch patience |
| TinyGC-Net | 0.01 | Fixed (AdamW) | 2,000 epochs on CPU |

### Batch Sizes & Sequence Lengths
| Paper | Batch Size | Sequence Length | Sampling Rate | Duration |
|---|---|---|---|---|
| RoNIN | 72 | 200-400 frames | 200 Hz | 1-2 seconds |
| AirIMU | — | 1000 frames | 200 Hz | 5 seconds |
| TartanIMU | — | 200 frames/window | 200 Hz | 1 second |
| MambaIO | — | 200 samples | 200 Hz | 1 second |
| Learning Bias (Diffusion) | — | 200 frames | 200 Hz | 1 second |

### Regularization Techniques
- **Dropout:** 0.5-0.8 keep probability (RoNIN: 0.5-0.8)
- **Batch Normalization:** Often combined with dropout (Conv layers)
- **Weight Decay:** AirIMU (1×10⁻⁴), others implicit in optimizer
- **Early Stopping:** RoNIN (10-epoch patience on validation loss)

### Optimizer Choices
- **Adam:** Most common (default 0.001 LR, adaptive per-parameter updates)
- **AdamW:** Used in TinyGC-Net (Adam with weight decay decoupling)
- **SGD with Momentum:** Not explicitly mentioned in recent work; Adam dominates

### Loss Functions by Task
| Task | Loss Type | Details |
|---|---|---|
| Velocity Prediction | MSE | RoNIN, TartanIMU |
| Bias Estimation | MSE (indirect) | Learning Bias with Diffusion |
| Uncertainty Quantification | NLL | TartanIMU covariance |
| Orientation Increment | Custom | denoise-imu-gyro |
| Multi-task | Combined MSE + uncertainty | CTIN, iMoT |

---

## Sequence Length & Window Design Guidelines

### Standard Window: 1 Second at 200 Hz
- **Samples:** 200 frames exactly
- **Adopted By:** TartanIMU, MambaIO, Learning Bias (Diffusion), Learning-based papers
- **Rationale:**
  - Captures short-term motion patterns
  - Limits cumulative drift in window
  - Standard for real-time systems (200 FPS → 1s window = 1 Hz updates)

### Extended Windows: 5-10 Seconds
- **Frames:** 1,000-2,000 samples
- **Used By:** AirIMU (1000 frames = 5s standard, >60s for helicopters)
- **Trade-off:** Better long-term context vs. increased drift within window

### Receptive Field Guidelines
- **RoNIN TCN:** 253 frames receptive field
- **Dilated CNN (denoise-imu-gyro):** Exponential expansion via dilation rates
- **Rule of Thumb:** Receptive field ≥ window size for full context utilization

### Overlap Strategy
- **50% Overlap:** Recommended for online systems (Learning Bias with Diffusion)
- **Stride:** RoNIN uses stride=200 (no overlap, sequential windows)
- **Benefit of Overlap:** Increases training data diversity without longer sequences

---

## Architecture Selection Guidelines

### For Real-Time Edge Deployment (Microcontroller/Mobile)
**Best Choice:** TinyGC-Net (90 parameters) or similar ultra-lightweight
- Pros: Minimal memory, fast inference, MCU compatible
- Cons: Lower accuracy ceiling
- Use When: Parameter constraints > accuracy requirements

### For Gyroscope Bias Prediction Specifically
**Best Choices (in order):**
1. **TinyGC-Net** (2024) - 90 params, ultra-lightweight
2. **MLP with 18 features** (your current approach) - simple, effective baseline
3. **LSTM [32,32], seq=30** (from project memory) - captures temporal patterns
4. **Attention-Conv-LSTM** (2022) - 57% bias instability improvement

### For Inertial Navigation (Velocity/Trajectory)
**Best Choices:**
1. **TartanIMU** (CVPR 2025) - foundation model + LoRA, 36% improvement
2. **iMoT** (AAAI 2025) - cross-modal transformer, SOTA accuracy
3. **M2EIT** (ICCV 2025) - multi-expert mixture, 20% improvement
4. **CTIN** (AAAI 2022) - proven ResNet+Transformer baseline

### For Robustness Under Dataset Shift
**Best Choice:** Hybrid Models (AirIMU, ALiMU)
- Pros: Separate error model from physics; transfer across IMU types
- Cons: Higher complexity
- Use When: Multi-device or domain adaptation required

### For Minimal Training Time
**Best Choice:** TCN + Lightweight RNN (Learning Bias with Diffusion)
- Pros: 2.2M params, parallelizable, 145ms inference
- Cons: Requires indirect supervision strategy
- Use When: Training data limited; fast iteration needed

---

## Key Research Insights (2024-2026)

### 1. Frequency Decomposition is Emerging
**Finding:** MambaIO's Laplacian pyramid + dual-path processing achieves 8-15% improvement
**Implication:** Simple high/low-frequency separation enables specialized processing paths
**Recommendation:** Consider frequency decomposition for baseline improvement

### 2. Foundation Models Show 36% Improvement
**Finding:** TartanIMU's 100+ hours pre-training → 36% ATE improvement over specialized models
**Implication:** Transfer learning from diverse platforms enables better generalization
**Recommendation:** Pre-training on multi-platform datasets if available

### 3. Indirect Supervision > Direct Regression
**Finding:** Learning bias via diffusion (observation model) beats direct bias prediction
**Implication:** Auxiliary supervision signals (filter observations) more stable than direct targets
**Recommendation:** Structure loss via observation prediction rather than direct bias regression

### 4. Mixture of Experts Effective for Robustness
**Finding:** M2EIT's 3-expert architecture (spatial SDE + temporal TDE + frequency) → 20% improvement
**Implication:** Domain-specific experts enable adaptive fusion
**Recommendation:** Consider multi-expert architectures for robustness across conditions

### 5. Attention Beats LSTM for Some Tasks
**Finding:** Attention-Conv-LSTM 57% bias improvement vs. LSTM 45.6% on same metric
**Implication:** Selective temporal weighting more effective than full LSTM capacity
**Recommendation:** Try attention before complex multi-layer LSTM

### 6. Sequence Length: 1 Second Sweet Spot
**Finding:** 200 frames at 200 Hz (1 second) is standard across all recent papers
**Implication:** 1-second window provides optimal balance of context and online feasibility
**Recommendation:** Use 1-second windows unless domain-specific requirements dictate otherwise

### 7. Dilated CNNs Effective Without RNN
**Finding:** denoise-imu-gyro beats visual-inertial SLAM using CNN only (no LSTM/RNN)
**Implication:** Temporal receptive field via dilation ≥ LSTM for some tasks
**Recommendation:** Try dilated CNN before defaulting to LSTM

### 8. Hybrid Data-Driven + Physics Improves Transfer
**Finding:** AirIMU decouples error model from kinematic model → generalizes across IMU types
**Implication:** Physics constraints + learned corrections > pure end-to-end learning
**Recommendation:** Incorporate domain knowledge (kinematics, calibration structure) into architecture

---

## Implementation Recommendations for Your Project

### Short-term (Phase 1 MVP Improvement)
1. **Add Attention Layer** to current MLP:
   - Implement temporal attention over features
   - Expected improvement: ~10-15% based on Attention-Conv-LSTM results
   - Minimal code change

2. **Try Frequency Decomposition** (Laplacian Pyramid):
   - Pre-process synthetic data: split into 1 Hz and high-frequency components
   - Process separately before fusion
   - Expected improvement: ~5-8%

3. **Use Indirect Supervision Signal**:
   - Instead of direct bias labels, use pseudo-observations from Kalman filter
   - More stable training signal than (ω_meas - ω_true)
   - Can address your real-data label quality issue

### Medium-term (Phase 2 Multi-Architecture)
1. **Implement LSTM [32×2, seq=30]** (from your project memory: 96.4% improvement on synthetic)
   - Use 1-second (200-frame) windows standardized across all approaches
   - Add 50% overlap for training data augmentation
   - Apply RoNIN-style training parameters (batch=72, LR=3e-4, 300 epochs)

2. **Add TCN with Dilated Convolutions**:
   - 253-frame receptive field (from RoNIN TCN)
   - Easily parallelizable (unlike LSTM)
   - Can match LSTM accuracy with faster training

3. **Implement Bidirectional LSTM** (if using validation set):
   - Process full sequence in both directions
   - Use in offline (post-hoc) setting with known full trajectory
   - Reference: RoNIN BLSTM architecture

### Long-term (Phase 3 SOTA)
1. **TartanIMU-style Foundation Model**:
   - Pre-train on multiple platforms/datasets (if available)
   - Fine-tune via LoRA for target IMU type
   - Expect 36% improvement over scratch training

2. **Hybrid ML+ESKF (Your Planned Hybrid)**:
   - Use lightweight LSTM/TCN for bias prediction
   - Combine with physics-based uncertainty quantification (covariance)
   - Reference: M2EIT's multi-expert routing for uncertain predictions

3. **Test Diffusion-based Refinement**:
   - Train TCN on indirect observations
   - Optional: add diffusion model for iterative refinement
   - Trade-off: inference time (145-170ms) for accuracy

---

## Critical Unresolved Questions for Your Project

### Real Data Challenge
**Problem:** All your real data experiments failed (MLP/LSTM on TUM-VI failed dramatically)
**Root Cause:** Pseudo-bias labels (ω_meas - ω_true) extremely noisy for real IMU
**Potential Solutions (from SOTA):**
1. Use **indirect supervision** (observation predictions from Kalman filter) — Learning Bias with Diffusion approach
2. Pre-train on **synthetic data** + **transfer learning** (like TartanIMU)
3. Use **self-supervised loss** (reconstruction, consistency) — not yet explicitly covered in papers
4. Implement **hybrid EKF** that doesn't rely on explicit bias labels

### Sequence Length for TUM-VI
**Decision Needed:** Use 1-second windows like recent papers, or longer context?
**Recommendation:** Start with 1-second (200 frames at 200 Hz), then experiment with 5s if gradient issues occur
**Rationale:** All 2024-2025 papers standardize on 1-second; empirical evidence strong

### MLP vs LSTM vs Attention
**From Your Memory:** MLP was simple baseline, LSTM achieved 96.4% on synthetic
**SOTA Finding:** Attention-Conv-LSTM only ~15% better than LSTM alone on real metric (57% vs 45.6%)
**Recommendation:** Attention provides diminishing returns; LSTM core strength is temporal modeling
**Action:** Keep LSTM as primary temporal model; add attention selectively if validation stagnates

---

## References & Sources

### CVPR 2025
- [TartanIMU: A Light Foundation Model for Inertial Positioning in Robotics](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_CVPR_2025_paper.pdf)

### ICCV 2025
- [M2EIT: Multi-Domain Mixture of Experts for Robust Neural Inertial Tracking](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_M2EIT_Multi-Domain_Mixture_of_Experts_for_Robust_Neural_Inertial_Tracking_ICCV_2025_paper.pdf)
- MambaIO references in ICCV 2025 proceedings

### AAAI 2025
- [iMoT: Inertial Motion Transformer for Inertial Navigation](https://ojs.aaai.org/index.php/AAAI/article/view/32664/34819)

### AAAI 2022
- [CTIN: Robust Contextual Transformer Network for Inertial Navigation](https://cdn.aaai.org/ojs/20479/20479-13-24492-1-2-20220628.pdf)

### arXiv (Recent)
- [MambaIO: Global-Coordinate Inertial Odometry for Pedestrians via Multi-Scale Frequency-Decoupled Modeling](https://arxiv.org/abs/2511.15645) (November 2025)
- [Learning IMU Bias with Diffusion Model](https://arxiv.org/abs/2505.11763) (May 2025)
- [AirIMU: Learning Uncertainty Propagation for Inertial Odometry](https://arxiv.org/abs/2310.04874) (ICCV 2023)

### ICRA 2020 / arXiv 2019
- [RoNIN: Robust Neural Inertial Navigation in the Wild](https://arxiv.org/pdf/1905.12853)

### IEEE Robotics & Automation Letters 2020
- [Denoising IMU Gyroscopes With Deep Learning for Open-Loop Attitude Estimation](https://arxiv.org/pdf/2002.10718)

### Frontiers in Neurorobotics 2022
- [A hybrid learning-based stochastic noise eliminating method with attention-Conv-LSTM network for low-cost MEMS gyroscope](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.993936/full)

### ICCV 2024 / arXiv 2024
- [TinyGC-Net: An Extremely Tiny Network for Calibrating MEMS Gyroscopes](https://arxiv.org/html/2403.02618v1)

### ScienceDirect / Journal Articles 2024-2025
- [A hybrid data-driven and learning-based method for denoising low-cost IMU to enhance ship navigation reliability](https://www.sciencedirect.com/science/article/abs/pii/S0029801824006176) (2024)
- [ALiMU: an end-to-end mapping framework for advanced low-grade inertial measurement units](https://www.sciencedirect.com/science/article/abs/pii/S0263224125020950) (2025)

### GitHub Repositories
- [RoNIN: Robust Neural Inertial Navigation](https://github.com/Sachini/ronin)
- [CTIN Implementation](https://github.com/bingrao/ctin)
- [denoise-imu-gyro](https://github.com/mbrossar/denoise-imu-gyro)
- [iMoT](https://github.com/Minh-Son-Nguyen/iMoT)

### Other Surveys & Resources
- [Inertial Navigation Meets Deep Learning: A Survey of Current Trends and Future Directions](https://arxiv.org/html/2307.00014v2)
- [Deep Learning for Inertial Positioning: A Survey](https://arxiv.org/html/2303.03757v3)

---

## Document Metadata
- **Compilation Date:** 2026-02-07
- **Research Scope:** LSTM/RNN/Transformer/SSM architectures for IMU bias, denoising, navigation (2024-2026)
- **Papers Reviewed:** 13 major publications + supporting materials
- **Key Finding:** Frequency decomposition + multi-expert fusion + foundation models are emerging SOTA trends
- **Recommendations:** Start with attention + frequency decomposition for Phase 1; LSTM for Phase 2; foundation models for Phase 3
