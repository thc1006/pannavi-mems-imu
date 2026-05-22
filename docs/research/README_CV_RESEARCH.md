# Cross-Validation Research Resources (2024-2026)

**Complete Research Package for IMU Time-Series ML Cross-Validation**

---

## Quick Navigation

You have 4 complementary documents to support your TUM-VI cross-validation work:

```
┌─────────────────────────────────────────────────────────────────┐
│              Your TUM-VI Cross-Validation Project                │
└──────────┬──────────────────────────────────────────────┬────────┘
           │                                              │
   ┌───────▼─────────┐                          ┌────────▼────────┐
   │ QUICK START     │                          │ DEEP REFERENCE  │
   │ (30 min)        │                          │ (Bookmark)      │
   └───────┬─────────┘                          └────────┬────────┘
           │                                              │
   ┌───────▼──────────────────────┐            ┌─────────▼──────────┐
   │ 1. CV_QUICK_REFERENCE.md     │            │ 3. RESEARCH_MATRIX │
   │    (one-page cheat sheet)    │            │    (comprehensive) │
   │    - TL;DR answers           │            │    - Papers cited  │
   │    - Code skeleton           │            │    - Benchmarks    │
   │    - Common mistakes         │            │    - Venue stds    │
   │    - Print this!             │            │    - Reading order │
   └─────────────────────────────┘            └────────────────────┘
           │
   ┌───────▼───────────────────────────────────┐
   │ 2. CROSS_VALIDATION_BEST_PRACTICES.md     │
   │    (comprehensive guide)                  │
   │    - 12 sections, 430+ lines              │
   │    - Practical code examples              │
   │    - Reporting templates                  │
   │    - Read as you implement                │
   └──────────────────────────────────────────┘
           │
   ┌───────▼───────────────────────────────────┐
   │ 4. SOURCES.md (Full citations)            │
   │    - 40+ papers/resources                 │
   │    - BibTeX format                        │
   │    - Links to arXiv/GitHub/blogs          │
   │    - When you need to cite something      │
   └──────────────────────────────────────────┘
```

---

## Which Document to Read First?

### Are you...

**In a hurry?** (5 minutes)
→ Read **CV_QUICK_REFERENCE.md** TL;DR table only

**Getting started?** (30 minutes)
→ Read **CV_QUICK_REFERENCE.md** completely (print it!)

**Implementing LOSO CV?** (2 hours)
→ Read **CROSS_VALIDATION_BEST_PRACTICES.md** § 1, 2, 5, 9

**Writing a paper?** (3 hours)
→ Read **RESEARCH_MATRIX_2024_2026.md** + use **SOURCES.md**

**Defending your methodology?** (1 hour)
→ Cite **arXiv:2512.06932** (leakage quantification)
→ Reference **RESEARCH_MATRIX_2024_2026.md** § 6 (reporting standards)

**Handling LSTM validation?** (1 hour)
→ Read **CROSS_VALIDATION_BEST_PRACTICES.md** § 3
→ Code: **CV_QUICK_REFERENCE.md** "LSTM Special Handling"

---

## File Locations

All documents are in this directory:

```
/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/
├── docs/
│   ├── CROSS_VALIDATION_BEST_PRACTICES.md   [29 KB, 430+ lines]
│   ├── CV_QUICK_REFERENCE.md                 [6.3 KB, 1 page]
│   ├── RESEARCH_MATRIX_2024_2026.md          [16 KB, 6 pages]
│   └── README_CV_RESEARCH.md                 [this file]
├── RESEARCH_SUMMARY.md                       [navigation guide]
└── SOURCES.md                                [40+ citations]
```

---

## Document Descriptions

### 1. CV_QUICK_REFERENCE.md (6.3 KB)

**Purpose**: One-page cheat sheet you can print and keep at your desk

**Contains**:
- TL;DR table (8 questions & answers)
- Validation code skeleton (copy-paste ready)
- Window extraction: right vs wrong
- Reporting checklist (7 items)
- Metrics formulas (numpy + scipy code)
- LSTM special handling
- Common mistakes (8 patterns to avoid)
- YAML config template

**Best for**: Quick lookup while coding, printing, reference at desk

**Read time**: 10 minutes (or bookmark for 30-second lookups)

---

### 2. CROSS_VALIDATION_BEST_PRACTICES.md (29 KB, 430+ lines)

**Purpose**: Comprehensive guide covering all aspects of IMU time-series validation

**Contains 12 sections**:
1. **LOSO vs K-Fold** — Why LOSO is gold standard
2. **Data Leakage Risks** — Window extraction timing
3. **LSTM/Temporal Models** — Post-split sequence generation
4. **Normalization Strategies** — Global vs per-sequence vs RevIN
5. **Reporting Standards** — Mean ± std, CI, confidence intervals
6. **RMSE Gain & Leakage Detection** — Quantifying validation bias
7. **Sequence Length Imbalance** — Handling varying durations
8. **Generalization Gap Analysis** — Measuring domain shift
9. **Practical Implementation** — TUM-VI validator Python code
10. **Config Template** — YAML example for your project
11. **Recent Papers** — Key citations (2024-2026)
12. **Summary Table** — Strategy comparison matrix

**Best for**: Detailed design decisions, implementation guide, reporting

**Read time**: 1.5–2 hours (can skip sections as needed)

---

### 3. RESEARCH_MATRIX_2024_2026.md (16 KB, structured tables)

**Purpose**: Comprehensive research reference with 40+ papers organized by topic

**Contains 13 sections**:
1. **Cross-Validation Methodology** — 10 papers (time-series + IMU-specific)
2. **Gyroscope/Bias Estimation** — 6 papers (2024-2026)
3. **Denoising & Error Modeling** — LSTM/CNN approaches
4. **Normalization Strategies** — 5 methods compared (StandardScaler, RevIN, EvoMSN, etc.)
5. **Data Leakage Quantification** — Empirical RMSE Gain table
6. **Reporting Standards** — Venue-specific requirements (ICRA, IROS, NeurIPS, IEEE)
7. **Domain Shift & Generalization Gap** — Measured gaps by task
8. **TUM-VI & EuRoC Details** — Dataset properties, validation practices
9. **LSTM-Specific Validation** — Sequence generation timing results
10. **Tools & Resources** — Python libraries, GitHub repos (curated)
11. **Recommended Reading Order** — Tier 1/2/3 papers
12. **Do's & Don'ts** — Quick checklist
13. **Full Checklist** — 28-item pre-experiment checklist

**Best for**: Literature review, citing papers, benchmarking, venue standards

**Read time**: 30 minutes (skim) to 2 hours (deep dive)

---

### 4. SOURCES.md (Complete Citation Index)

**Purpose**: Full bibliography with links, DOIs, and metadata

**Contains**:
- **Primary Research**: 11 arXiv papers (2019-2025)
- **Foundational References**: Hyndman blog, FPP3, Medium posts
- **IEEE/Conference Papers**: ICRA, IROS, RA-L proceedings
- **Journal Papers**: Sensors, Frontiers, MDPI (2019-2025)
- **GitHub Repositories**: 3 curated repos
- **Datasets**: TUM-VI, EuRoC properties
- **Tools & Software**: Python libraries, R packages
- **Textbooks**: Free online references
- **Venue-Specific Standards**: ICRA/IROS/ICLR/NeurIPS
- **BibTeX Citations**: Ready-to-copy formats
- **Keywords**: For further searching
- **Disclaimer**: How to find new papers (arXiv, Google Scholar)

**Best for**: Creating bibliography, finding papers, citing sources

**Read time**: 5 minutes (lookup) to 30 minutes (full review)

---

## Implementation Roadmap

### Week 1: Design & Understand

- [ ] **Day 1**: Read CV_QUICK_REFERENCE.md (10 min)
- [ ] **Day 2**: Read BEST_PRACTICES.md § 1–3 (45 min)
- [ ] **Day 3**: Understand RMSE Gain (BEST_PRACTICES.md § 6)
- [ ] **Day 4**: Plan TUM-VI LOSO loop (6 folds)
- [ ] **Day 5**: Review code example in BEST_PRACTICES.md § 9

**Deliverable**: Design document for your CV strategy

### Week 2: Implementation

- [ ] **Day 6**: Implement TUM_VI_LOSOValidator class
- [ ] **Day 7**: Add global StandardScaler (fit on train only)
- [ ] **Day 8**: Implement post-split window extraction
- [ ] **Day 9**: Add per-fold metric tracking
- [ ] **Day 10**: Run baseline LOSO CV on MLP

**Deliverable**: Working LOSO CV loop with 6 folds

### Week 3: Validation & Reporting

- [ ] **Day 11**: Compute RMSE Gain (should be <5%)
- [ ] **Day 12**: Compare LOSO vs shuffled k-fold (leakage test)
- [ ] **Day 13**: Measure generalization gap (room 1 → 2–6)
- [ ] **Day 14**: Create per-room error table + 95% CI
- [ ] **Day 15**: Write up validation methodology

**Deliverable**: Publication-ready validation report

---

## Key Takeaways (For Your TUM-VI Work)

### The Top 3 Things to Remember

1. **Leave-One-Room-Out (LOSO), 6 Folds**
   - Best practice for multi-room benchmarks
   - Very low leakage (<2%)
   - Standard in robotics conferences (ICRA, IROS)

2. **Extract Windows AFTER Splitting, Not Before**
   - Extract all windows → split = 10–20% leakage (bad)
   - Split rooms → extract windows = <2% leakage (good)
   - Proven by arXiv:2512.06932 (Dec 2025)

3. **Report Mean ± Std + 95% CI + Per-Fold Table**
   - Single number is not enough
   - Show robustness (low std = good)
   - Confidence intervals more informative than std alone

### The Top 3 Things to Avoid

1. **Don't shuffle data randomly** (breaks temporal order)
2. **Don't fit normalizer on test data** (data leakage)
3. **Don't extract windows before splitting** (temporal leakage)

---

## Quick Code Template

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# LOSO loop
results = []
for test_room in [1, 2, 3, 4, 5, 6]:
    train_rooms = [r for r in [1,2,3,4,5,6] if r != test_room]

    # 1. Load data
    train_omega = np.concatenate([load_room(r) for r in train_rooms])
    test_omega = load_room(test_room)

    # 2. Fit scaler on TRAINING ONLY
    scaler = StandardScaler()
    scaler.fit(train_omega)

    # 3. Normalize
    train_norm = scaler.transform(train_omega)
    test_norm = scaler.transform(test_omega)

    # 4. Extract windows AFTER split
    train_win = extract_windows(train_norm)
    test_win = extract_windows(test_norm)

    # 5. Train & evaluate
    model.fit(train_win, train_labels)
    error = model.evaluate(test_win, test_labels)
    results.append(error)

# 6. Report
print(f"Error: {np.mean(results):.3f} ± {np.std(results):.3f} deg")
```

---

## When to Cite Which Paper

| Situation | Cite |
|-----------|------|
| "Why is LOSO better than k-fold?" | Hyndman blog + arXiv:2512.06932 |
| "How much leakage from shuffled CV?" | arXiv:2512.06932 (RMSE Gain table) |
| "How to extract windows safely?" | BEST_PRACTICES.md § 2 |
| "Gyroscope bias prediction baseline?" | arXiv:2409.00488 (Sept 2024) |
| "LSTM denoising on TUM-VI?" | arXiv:2002.10718 (Brossard et al.) |
| "Reporting standards in robotics?" | RESEARCH_MATRIX.md § 6 (ICRA/IROS) |
| "Generalization gap in IMU?" | arXiv:2508.12213 (HAR survey) |
| "RevIN normalization details?" | arXiv:2409.19718 (EvoMSN) |

---

## Document Statistics

| Metric | Count |
|--------|-------|
| **Documents** | 4 main + 2 index files |
| **Total Pages** | 60+ (if printed) |
| **Total Words** | 20,000+ |
| **Papers Cited** | 40+ |
| **Code Examples** | 15+ |
| **Tables** | 20+ |
| **arXiv Papers** | 11 (2019-2025) |
| **Conference Papers** | 5+ (ICRA/IROS/NeurIPS) |
| **Journal Papers** | 8+ (2019-2025) |

---

## Troubleshooting: Can't Find What You Need?

**Q: How do I report results?**
→ CROSS_VALIDATION_BEST_PRACTICES.md § 5 + CV_QUICK_REFERENCE.md "Reporting Checklist"

**Q: Is my window extraction leaky?**
→ CV_QUICK_REFERENCE.md "Window Extraction: Right vs Wrong"

**Q: How to handle LSTM validation?**
→ BEST_PRACTICES.md § 3 + arXiv:2512.06932

**Q: What's the domain shift risk?**
→ BEST_PRACTICES.md § 8 + RESEARCH_MATRIX.md § 7

**Q: Should I use per-room normalization?**
→ BEST_PRACTICES.md § 4 (answer: no, use global)

**Q: How to measure generalization gap?**
→ BEST_PRACTICES.md § 8 + code example in § 9

**Q: What papers back this up?**
→ SOURCES.md + RESEARCH_MATRIX.md

**Q: Need a quick citation?**
→ SOURCES.md "BibTeX Examples"

---

## Tips for Success

1. **Print CV_QUICK_REFERENCE.md** — Keep at desk for instant lookup
2. **Bookmark BEST_PRACTICES.md § 9** — Use the TUM_VI_LOSOValidator code
3. **Reference RESEARCH_MATRIX.md § 6** — Know your venue's reporting standards
4. **Run the leakage test** (BEST_PRACTICES.md § 6) — Verify your CV is clean
5. **Report mean ± std** — Not just a single error number
6. **Include per-fold table** — Shows robustness and consistency
7. **Cite arXiv:2512.06932** — Most directly applicable (Dec 2025)
8. **Save your scaler** — StandardScaler state is needed at deployment

---

## Contact & Updates

**Last Updated**: 2026-02-07
**Status**: Complete, research-backed, practical
**Coverage**: 2024-2026 research + foundational references
**Maintenance**: Links and citations accurate as of date above

For the very latest papers, search:
- [arXiv](https://arxiv.org/) (keywords: IMU, cross-validation, time series)
- [Google Scholar](https://scholar.google.com/) (2024-2026 range)
- [Papers With Code](https://paperswithcode.com/) (with implementations)

---

## License & Usage

These documents are part of the MEMS AI Calibration PyTorch project.
Free to use, share, and modify for research and educational purposes.

---

**Happy cross-validating!**

Remember: **LOSO + post-split extraction + global normalization + mean ± std reporting = publication-ready validation.**
