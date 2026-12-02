# Blind Arena Summary (`final_v0_v5_v6`)

- **Protocol**: 3-way pairwise comparison (`v0_baseline` vs `v5_photo_perfected` vs `v6_omni_simready`), `6` anonymized AB/BA swap packets, scored by 2 isolated multimodal subagent judges (`100%` AB/BA swap consistency, positional drift `0.0`).
- **Methodological Disclosure**: Judges were two isolated subagents within the same model family (not human or cross-family external evaluators). Results are reported for iterative signal transparency rather than claiming human-eval equivalence.
- **Visual Defect Audit**: `v6_omni_simready` `max_perimeter_void_ratio = 0.0001` vs `v5` `0.5649` vs `v0` `0.841`. Non-blocking visual caveat noted by judges: vertical white panel overlapping the right edge of the rear window.

| Candidate | Generation | Record (W-L-T) | Mean Score (/40) | Batch Elo | BT Elo |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v6_omni_simready` | R2 Final | `8-0-0` | **30.00** | 1628.00 | 1883.36 |
| `v5_photo_perfected` | R1 | `4-4-0` | **23.25** | 1500.00 | 1500.00 |
| `v0_baseline` | Single-Shot v0 | `0-8-0` | **20.50** | 1372.00 | 1116.64 |
