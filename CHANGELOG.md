# Changelog

All notable changes to the Production-Grade RAG System are documented here.

## [Unreleased] - Retrieval Configuration Freeze

### Added
- Added configurable forward-only adjacency expansion to the retrieval pipeline.
- Introduced the environment variable `ENABLE_FORWARD_NEIGHBOR_EXPANSION`.
- Configured the feature flag to default to `false`, preserving the original retrieval behaviour unless explicitly enabled.
- Added support for top-3 semantic retrieval followed by forward-only adjacent chunk expansion.

### Retrieval Decision
- Selected top-3 forward-only adjacency expansion.
- Retained the original top-3 semantic retrieval as the default behaviour while generation comparison is evaluated.
- Forward-only expansion was selected over symmetric expansion to limit additional context while improving evidence retrieval.
- The feature will be enabled by default only if the 21-question generation comparison shows no material answer-quality degradation.

### Development Evaluation
- Evaluated retrieval expansion using the development split.
- Top-3 forward-only expansion improved complete retrieval hits from 9/21 to 14/21.
- No retrieval regressions were observed in the top-3 forward-only sweep.
- Generation quality comparison covers 21 baseline and expanded answer pairs.
- Final generation scoring decision: **Pending manual rubric-based evaluation.**

### Held-Out Evaluation
- Held-out evaluation is reserved for a one-time regression check after the development evaluation decision.
- No tuning or configuration changes will be based on held-out results.
- Held-out evaluation result: **Pending.**

### Known Failures

The following development questions remain documented as known failures or limitations:

| Question | Cause |
|---|---|
| Q03 | Evidence is distributed across multiple PDFs. One required passage is adjacent to a retrieved chunk, while another is not. |
| Q07 | Multiple evidence passages are required. One is non-adjacent, and other required passages need chunks on both sides of retrieved chunks. |
| Q15 | Conflicting internship details exist between the current Semester VI syllabus and older course book. Generation does not consistently resolve the outdated information. |
| Q20 | Retrieval finds the relevant evidence, but generation misses the best-two-out-of-three ISE averaging rule. |
| Q21 | Required evidence is located in previous adjacent chunks. Forward-only expansion cannot recover those chunks. |
| Q24 | The required evidence is adjacent to a chunk retrieved at rank 10, outside the selected top-3 expansion seeds. |
| Q25 | Retrieval finds the required evidence, but generation incorrectly explains the sender-window expansion after ACK 4. |

### Frozen Retrieval Configuration
- Semantic retrieval seed count: `3`.
- Adjacency expansion: forward-only.
- Expansion depth: one adjacent chunk per seed.
- Feature flag: `ENABLE_FORWARD_NEIGHBOR_EXPANSION`.
- Default flag value: `false` until generation evaluation is approved.
- Chunk size: `500` characters.
- Chunk overlap: `100` characters.
- Chunk stride: `400` characters.

No further retrieval tuning is planned after the held-out regression check. Any future retrieval changes should be treated as a new experiment with separate evaluation evidence.