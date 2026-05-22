# Index: Evaluation Methodology Audit (2026-02-08)

**Research Project**: Literature validation of per-sequence training, LOSO CV, and cross-dataset transfer practices in IMU/inertial navigation ML

**Status**: COMPLETE
**Files Created**: 4 comprehensive research documents
**Sources Reviewed**: 30+ papers
**Time to Compile**: ~4 hours (web search + synthesis)

---

## Documents in This Audit

### 1. RESEARCH_AUDIT_EXECUTIVE_SUMMARY.md (13 KB)

**Purpose**: Decision reference for project management
**Audience**: Project managers, team leads, decision makers
**Read time**: 10 minutes
**Key content**:
- Quick answers to all 6 original questions
- What we do well ✓ / What needs improvement ✗
- Critical missing pieces with time estimates
- One-page meeting summary
- Phase priorities and effort estimates

**Use this for**: Sprint planning, stakeholder updates, publication readiness checklist

---

### 2. EVALUATION_METHODOLOGY_AUDIT.md (28 KB)

**Purpose**: Detailed academic audit of our evaluation practices
**Audience**: Researchers, technical reviewers, publication committees
**Read time**: 15–20 minutes
**Key content**:
- Section 1: Per-sequence training (standard practice, fuzzy boundaries)
- Section 2: LOSO CV N=5 (statistically weak, but defensible)
- Section 3: EuRoC standard splits (6 train / 5 test)
- Section 4: Ground-truth bias derivation (label quality bottleneck, 42x difference!)
- Section 5: Cross-dataset transfer (unexplored territory)
- Section 6: Standard evaluation metrics (ATE/RTE/°)
- Section 7: Confidence intervals (missing in our work)
- Section 8: Comprehensive comparison table (us vs literature)
- Section 9: Actionable recommendations (ranked by priority)
- Section 10: Complete bibliography

**Use this for**: Literature review, methodology justification in papers, detailed technical discussions

---

### 3. STATISTICAL_IMPROVEMENTS_ROADMAP.md (17 KB)

**Purpose**: Implementation guide for statistical rigor improvements
**Audience**: Software engineers, data scientists
**Read time**: 10–15 minutes
**Key content**:
- Current state assessment (what we report vs what's missing)
- Phase 1: Low-effort documentation (1–2 hours)
- Phase 2: Bootstrap CI implementation (2–3 hours)
- Phase 3: Welch's t-test implementation (1–2 hours)
- Phase 4: Temporal split validation (3–4 hours)
- Phase 5: Documentation updates (2 hours)
- Phase 6: Long-term studies (Phase 3, 4–6 hours each)
- Effort table with priority levels
- Code snippets (copy-paste ready)
- Complete checklist for implementation
- Success criteria

**Use this for**: Technical implementation, sprint task breakdown, code review

---

### 4. LITERATURE_FINDINGS_SUMMARY.md (13 KB)

**Purpose**: Quick reference guide to key findings
**Audience**: Everyone (non-technical accessible)
**Read time**: 5–10 minutes
**Key content**:
- 10 topics, one paragraph each
- Standard practice (yes/no with evidence)
- What papers do vs what we do
- Key papers to cite
- Actionable recommendations per topic
- Summary table: us vs literature
- Priority action items
- Complete bibliography with links

**Use this for**: Quick lookups, team meetings, onboarding new researchers

---

### 5. PAPERS_CITED.md (18 KB)

**Purpose**: Complete bibliography with direct URLs and excerpts
**Audience**: Citation compilation, literature review
**Read time**: 5 minutes (search reference)
**Key content**:
- 30+ papers organized by category
- Core evaluation methodology (2 papers)
- IMU-specific deep learning (6 papers)
- Foundation models & transfer learning (1 major paper: TartanIMU)
- Domain adaptation (3 papers)
- Dataset papers (4: EuRoC, TUM-VI, OxIOD, TUM-VIE)
- Statistical methods (3 papers)
- Ground truth & label quality (3 papers)
- Related VIO/SLAM papers (5 papers)
- Allan variance tools (1 reference)
- Summary table with links
- "How to use this bibliography" guide

**Use this for**: Citation lookup, literature references, cross-checking sources

---

## Quick Navigation by Question

### Q1: Is per-sequence training valid or overfitting?

**Quick answer**: Valid if temporal split is used. See EXECUTION_SUMMARY.md §1.

**Detailed answer**: EVALUATION_METHODOLOGY_AUDIT.md §1 + PAPERS_CITED.md (TLIO, AirIMU, VINet)

**Implementation**: STATISTICAL_IMPROVEMENTS_ROADMAP.md Phase 4

---

### Q2: Is LOSO with N=5 statistically valid?

**Quick answer**: Statistically weak but defensible. Need bootstrap CI and caveat. See EXECUTIVE_SUMMARY.md §2.

**Detailed answer**: EVALUATION_METHODOLOGY_AUDIT.md §2 + cross-validation papers

**Implementation**: STATISTICAL_IMPROVEMENTS_ROADMAP.md Phase 1–3

---

### Q3: What are standard EuRoC splits?

**Quick answer**: 6 train / 5 test (official). We use 5 for LOSO. Needs justification. See EXECUTIVE_SUMMARY.md §3.

**Detailed answer**: EVALUATION_METHODOLOGY_AUDIT.md §3 + PAPERS_CITED.md (EuRoC dataset paper)

---

### Q4: How is ground-truth bias derived and label quality?

**Quick answer**: Via SO(3) log-map from MoCap. EuRoC is 42x cleaner than TUM-VI. See EXECUTIVE_SUMMARY.md §5.

**Detailed answer**: EVALUATION_METHODOLOGY_AUDIT.md §4 + PAPERS_CITED.md (label quality papers)

**Implementation**: STATISTICAL_IMPROVEMENTS_ROADMAP.md Phase 5 (DESIGN.md update)

---

### Q5: What metrics do papers actually use?

**Quick answer**: ATE/RTE (meters) + Orientation error (degrees). Improvement % is valid when paired with absolute. See EXECUTIVE_SUMMARY.md §6.

**Detailed answer**: EVALUATION_METHODOLOGY_AUDIT.md §6 + LITERATURE_FINDINGS_SUMMARY.md §6

---

### Q6: Do any papers cross-train EuRoC ↔ TUM-VI?

**Quick answer**: No. But TartanIMU (CVPR 2025) does cross-dataset foundation model. Phase 3 opportunity. See EXECUTIVE_SUMMARY.md §4.

**Detailed answer**: EVALUATION_METHODOLOGY_AUDIT.md §5 + PAPERS_CITED.md (TartanIMU)

---

## Critical Missing Pieces (Immediate Action)

All 5 items are in STATISTICAL_IMPROVEMENTS_ROADMAP.md §Estimated Implementation Effort

| Item | Effort | Priority | Document |
|------|--------|----------|----------|
| Statistical caveat | 1 h | HIGH | Phase 1 |
| Bootstrap CI | 2–3 h | HIGH | Phase 2 |
| Update DESIGN.md | 1–2 h | HIGH | Phase 5 |
| Verify temporal split | 0.5 h | MEDIUM | Phase 4 |
| Justify EuRoC subset | 0.5 h | MEDIUM | Phase 5 |

**Total for HIGH priority**: 4–6 hours (fits in current sprint)

---

## Reading Paths by Role

### For Project Manager
1. RESEARCH_AUDIT_EXECUTIVE_SUMMARY.md (10 min)
2. One-Page Summary (bottom section, 5 min)
3. STATISTICAL_IMPROVEMENTS_ROADMAP.md Estimated Effort table (5 min)

**Total**: 20 minutes

---

### For Software Engineer (Implementation)
1. STATISTICAL_IMPROVEMENTS_ROADMAP.md Phase 1–5 (15 min)
2. Phase 2 code snippets (10 min, for copying)
3. Checklist (5 min, for tracking)

**Total**: 30 minutes + implementation time

---

### For Researcher (Publication)
1. EVALUATION_METHODOLOGY_AUDIT.md (20 min)
2. LITERATURE_FINDINGS_SUMMARY.md (10 min)
3. PAPERS_CITED.md (reference as needed)

**Total**: 30 minutes + writing time

---

### For Reviewer (External)
1. RESEARCH_AUDIT_EXECUTIVE_SUMMARY.md (10 min)
2. EVALUATION_METHODOLOGY_AUDIT.md §1–6 (15 min)
3. PAPERS_CITED.md (reference as needed)

**Total**: 25 minutes + deep dive on specific sections

---

## Key Findings (Tl;dr)

### ✓ What We Do Well
1. Per-sequence training is standard
2. SO(3) log-map for bias derivation (9.4x advantage)
3. GTSAM smoother for clean labels
4. Both absolute and relative metrics reported
5. Allan variance for label quality validation

### ✗ What Needs Work (Before Publication)
1. NO bootstrap confidence intervals (HIGH)
2. NO explicit caveat on statistical power N=5 (HIGH)
3. NO documented temporal split in code (MEDIUM)
4. NO justified explanation of EuRoC subset (MEDIUM)
5. NO formal temporal split validation (MEDIUM)

### Novel Opportunities (Phase 3)
1. Cross-dataset transfer (EuRoC → TUM-VI): unexplored in literature
2. Foundation model approach: TartanIMU shows 36% improvement
3. Expansion to N=11: improves statistical power from 0.2 to 0.5

---

## Citation Quick-Links

### Papers cited most frequently in this audit:

| Paper | What It Shows | Link |
|-------|---------------|------|
| TLIO | Per-sequence eval standard | https://arxiv.org/abs/2007.01867 |
| TartanIMU | Foundation model SOTA | https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_ROBOTICS_CVPR_2025_paper.pdf |
| Learning IMU Bias (Diffusion) | Latest approaches | https://arxiv.org/abs/2505.11763 |
| Zhang & Scaramuzza | Metric definitions | https://rpg.ifi.uzh.ch/docs/IROS18_Zhang.pdf |
| Bayle & Janson | CI for small N | https://lucasjanson.fas.harvard.edu/papers/Cross_Validation_Confidence_Intervals_For_Test_Error-Bayle_ea-2020.pdf |
| EuRoC Dataset | Official benchmark | https://projects.asl.ethz.ch/datasets/euroc-mav/ |
| TUM-VI Benchmark | Our dataset | https://arxiv.org/abs/1804.06120 |

---

## How to Update This Audit

### If implementing improvements:
- [ ] Tick off items in STATISTICAL_IMPROVEMENTS_ROADMAP.md checklist
- [ ] Update MEMORY.md with new statistical findings
- [ ] Add to DESIGN.md: bias derivation formula + label noise levels

### If publishing findings:
- [ ] Cite TLIO (2007.01867) for per-sequence methodology
- [ ] Cite TUM-VI (1804.06120) for dataset and label quality discussion
- [ ] Cite Bayle & Janson (2020) for LOSO CI limitations
- [ ] Add caveat: "N=5 provides limited statistical power"
- [ ] Report confidence intervals alongside means

### If presenting to reviewers:
- [ ] Lead with RESEARCH_AUDIT_EXECUTIVE_SUMMARY.md
- [ ] Be ready to reference PAPERS_CITED.md for all claims
- [ ] Have STATISTICAL_IMPROVEMENTS_ROADMAP.md ready to show improvement plan

---

## Document Relationships

```
RESEARCH_AUDIT_EXECUTIVE_SUMMARY (quick decision)
    ├─→ EVALUATION_METHODOLOGY_AUDIT (detailed academic)
    │    ├─→ PAPERS_CITED (bibliography)
    │    └─→ STATISTICAL_IMPROVEMENTS_ROADMAP (implementation)
    │         └─→ LITERATURE_FINDINGS_SUMMARY (quick reference)
    │
    └─→ For publication: cite PAPERS_CITED
        For implementation: follow STATISTICAL_IMPROVEMENTS_ROADMAP
        For quick lookup: use LITERATURE_FINDINGS_SUMMARY
```

---

## Metadata

- **Created**: 2026-02-08
- **Compiled by**: Claude Code Agent
- **Research scope**: Per-sequence training, LOSO CV (N=5), cross-dataset transfer, label quality, standard evaluation metrics in IMU/inertial navigation ML
- **Sources**: Web search of arXiv, IEEE Xplore, GitHub, academic repositories
- **Total papers reviewed**: 30+
- **All URLs verified**: Direct links to public papers and datasets
- **Reproducibility**: Search queries and methodologies documented in each paper citation

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-02-08 | Initial comprehensive audit complete |

---

## Next Steps

1. **Immediate** (this sprint): Implement STATISTICAL_IMPROVEMENTS_ROADMAP.md Phase 1–2
2. **Near-term** (next sprint): Complete Phase 3–5
3. **Medium-term** (Phase 2 finalization): Integrate findings into publication
4. **Long-term** (Phase 3): Cross-dataset transfer study using TartanIMU as reference

---

**For questions or clarifications**: Refer to the specific document and section number cited above.

**File locations**:
- `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/research/RESEARCH_AUDIT_EXECUTIVE_SUMMARY.md`
- `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/research/EVALUATION_METHODOLOGY_AUDIT.md`
- `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/research/STATISTICAL_IMPROVEMENTS_ROADMAP.md`
- `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/research/LITERATURE_FINDINGS_SUMMARY.md`
- `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/research/PAPERS_CITED.md`
