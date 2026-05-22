# Test Coverage Gaps: tests/test_reporting.py vs ADR-001

## Quick Stats
- **Current Tests:** 6
- **Recommended Tests:** 30-35
- **ADR-001 Coverage:** ~40% → Target: >90%
- **Estimated Implementation Time:** 4-6 hours

---

## Critical Missing Tests (Priority 1 - Add First)

### 1. Room2-6 Summary Testing (ADR-001 Core Requirement)
**Gap:** No tests validate room2-6 aggregate structure or 6-room scenarios
```python
# Missing: Test with full 6-room TUM-VI dataset
def test_room2_6_summary_with_full_tumvi_dataset()
# Missing: Validate room list excludes room1
def test_room2_6_summary_excludes_room1_from_list()
# Missing: Verify output structure
def test_room2_6_summary_has_required_fields()
```

### 2. Huber Decision Edge Cases
**Gap:** Only 2 scenarios tested, missing boundary conditions
```python
# Missing: Exact tolerance boundary test
def test_decide_huber_default_at_exact_tolerance_boundary()
# Missing: Room2-6 regression scenario
def test_decide_huber_default_rejects_when_room2_6_regresses()
# Missing: Missing room1 error handling
def test_decide_huber_default_raises_when_room1_missing()
```

### 3. Finetune Comparison Robustness
**Gap:** Only happy path tested, no edge cases
```python
# Missing: Division by zero protection
def test_compare_finetune_reports_with_zero_baseline()
# Missing: Regression scenario (candidate worse than base)
def test_compare_finetune_reports_regression()
# Missing: Equal performance scenario
def test_compare_finetune_reports_no_improvement()
```

---

## Missing Edge Cases (Priority 2)

### summarize_folds()
- ❌ Single fold (n=1) - std calculation edge case
- ❌ Empty list after exclusion - error handling
- ❌ Case-insensitive room name matching
- ❌ Negative improvement percentages
- ❌ Numerical stability with large values

### compare_cv_reports()
- ❌ No exclusions (all rooms included)
- ❌ Multiple room exclusions
- ❌ Mismatched fold counts between base/candidate

### decide_huber_default()
- ❌ Room1 at exact tolerance boundary (≤ vs <)
- ❌ Custom room1 name parameter
- ❌ Output structure validation

---

## Missing Integration Tests (Priority 3)

### End-to-End ADR-001 Workflows
```python
# Missing: Complete decision workflow
def test_adr001_complete_huber_decision_workflow():
    """
    Validates:
    1. Generate room2-6 summaries
    2. Compare CV reports
    3. Make Huber decision
    4. Verify consistency across functions
    """

# Missing: Pretrain vs random comparison
def test_pretrain_vs_random_comparison_workflow():
    """ADR-001 requirement: Compare pretrained vs random init"""
```

---

## Test Organization Recommendations

### Current Structure (Flat)
```python
def test_summarize_folds_excludes_room1()
def test_compare_cv_reports_delta()
def test_decide_huber_default_flags_room1_regression()
# ... (3 more tests)
```

### Recommended Structure (Organized by Function)
```python
class TestSummarizeFolds:
    def test_basic_summary()
    def test_excludes_room1()
    def test_single_fold()
    def test_empty_after_exclusion()
    def test_case_insensitive_exclusion()
    # ... (8 tests total)

class TestDecideHuberDefault:
    def test_flags_room1_regression()
    def test_accepts_with_tolerance()
    def test_at_exact_tolerance_boundary()
    def test_rejects_room1_exceeds_tolerance()
    def test_rejects_room2_6_regression()
    # ... (8 tests total)

class TestCompareFinetuneReports:
    def test_basic_improvement()
    def test_zero_baseline_mse()
    def test_no_improvement()
    def test_regression()
    # ... (6 tests total)

class TestADR001Workflows:
    def test_complete_huber_decision_workflow()
    def test_pretrain_vs_random_workflow()
    # ... (3 tests total)
```

---

## Quick Wins (Easiest Tests to Add)

### 1. Output Structure Validation (15 minutes each)
```python
def test_summarize_folds_output_structure():
    summary = summarize_folds(_sample_folds())
    assert "n_folds" in summary
    assert "rooms" in summary
    assert "mean_final_error_deg" in summary
    # ... validate all fields
```

### 2. Boundary Conditions (20 minutes each)
```python
def test_decide_huber_default_at_exact_tolerance_boundary():
    # Change one line from existing test
    decision = decide_huber_default(base, candidate, room1_max_increase=1.0)
    assert decision["should_enable"] is True  # Verify boundary behavior
```

### 3. Error Handling (10 minutes each)
```python
def test_summarize_folds_empty_after_exclusion():
    with pytest.raises(ValueError, match="No folds left"):
        summarize_folds(_sample_folds(), exclude_rooms=["room1", "room2", "room3"])
```

---

## Implementation Roadmap

### Week 1: Critical Tests (Priority 1)
- [ ] Add 6-room dataset fixture
- [ ] Add 6 room2-6 summary tests
- [ ] Add 4 Huber decision edge case tests
- [ ] Add 4 finetune comparison tests
- **Total:** 14 tests | **Time:** ~3 hours

### Week 2: Robustness (Priority 2)
- [ ] Add 8 edge case tests (single fold, empty, case-insensitive, etc.)
- [ ] Add 4 error handling tests
- **Total:** 12 tests | **Time:** ~2 hours

### Week 3: Integration (Priority 3)
- [ ] Add 2 end-to-end workflow tests
- [ ] Refactor tests into class structure
- [ ] Add mutation testing
- **Total:** 2 tests + refactor | **Time:** ~2 hours

---

## Expected Outcomes

### Before
```bash
$ pytest tests/test_reporting.py -v
======================== 6 passed in 0.1s ========================
Coverage: ~70% lines, ~40% branches
ADR-001 Coverage: ~40%
```

### After
```bash
$ pytest tests/test_reporting.py -v
======================== 35 passed in 0.5s ========================
Coverage: >95% lines, >85% branches
ADR-001 Coverage: >90%
```

### Risk Reduction
- ✅ Catch room2-6 calculation bugs before production
- ✅ Prevent Huber decision logic regressions
- ✅ Validate pretrain vs random comparisons
- ✅ Ensure error handling for malformed data
- ✅ Verify numerical stability with edge cases

---

## Next Steps

1. **Review this assessment** with the team
2. **Prioritize tests** based on current development focus
3. **Create GitHub issues** for each priority group
4. **Assign tests** to developers
5. **Set coverage targets** in CI/CD pipeline
6. **Track progress** in sprint planning

---

## References
- Full assessment: `/tmp/test_coverage_assessment.md`
- ADR-001: `docs/adr/ADR-001-next-steps.md`
- Implementation: `src/mems_ai_calibration/reporting.py`
- Current tests: `tests/test_reporting.py`
