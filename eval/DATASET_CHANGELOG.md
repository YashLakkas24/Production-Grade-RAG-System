## Version 1.15 - 2026-12-19

### Q04 evidence expansion

- Added eight alternative evidence groups from course book.pdf.
- Source document: document_id 14.
- PDF pages: 7, 8, 9, 11, 13, 16, 19, 22.
- Each group contains one ISE duration passage and one ESE duration passage.
- Q04 now has 12 valid evidence groups, with one complete group sufficient.
- Clarified that Q04 tests standard durations. Semester II's Engineering Graphics & Design-specific durations are outside this question's scope.
- No questions added or removed.
- The dev and held-out split assignments remain unchanged.
- Previous baseline labels differ from version 1.15. Comparisons must account for this evidence-label expansion.
## Version 1.16 - 2026-12-19

### Q14 evidence expansion

- Added five alternative evidence groups from course book.pdf.
- Source document: document_id 14.
- PDF pages: 7, 10, 12, 14, 19.
- Each passage independently supports the 100-points/400-hours
  four-year requirement and the 48-hours/12-points milestone.
- Q14 now has six complete alternative evidence groups, including
  its original evidence from Sem 6 Scheme.pdf.
- The course book also contains 52-hours/13-points statements
  on pages 8, 17 and 22. These were not added as direct evidence
  for the question's specific 48-hour condition.
- No questions or split assignments changed.

## Version 1.17 - 2026-12-20

### Q19: Split PSO evidence into individual passages

**Question:** What are the four Programme Specific Outcomes (PSOs) defined for the Department of Artificial Intelligence and Machine Learning?

**Changes:**
- Replaced the single combined Q19 evidence passage with four individual evidence passages.
- Q19-E1: Programme Specific Outcome 1.
- Q19-E2: Programme Specific Outcome 2.
- Q19-E3: Programme Specific Outcome 3.
- Q19-E4: Programme Specific Outcome 4.
- All four passages are sourced from page 4 of `course book.pdf` (document_id 14).
- Changed the question category to `multiple_passages_same_pdf`.
- Retained `evidence_mode: all`, because all four PSOs are required to answer the question.
- Updated retrieval expectations to four evidence passages from one document.

**Reason for change:**

The original combined evidence passage was approximately 665 characters long, exceeding the 500-character chunk size. The evaluator could not identify which individual PSO passages were successfully retrieved. Splitting the evidence enables more precise retrieval diagnostics.

**Evaluation impact:**
- This is a ground-truth labeling change, not a retrieval algorithm change.
- Previous and new retrieval metrics should not be compared without accounting for the changed evidence granularity.
- No questions were added or removed.
- Dev/held-out split assignments remain unchanged.
- Corpus version remains `corpus_v1`.