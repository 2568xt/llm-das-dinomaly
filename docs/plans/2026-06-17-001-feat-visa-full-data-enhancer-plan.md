---
title: "feat: Add ViSA full-data enhancer training"
type: feat
status: completed
date: 2026-06-17
---

# feat: Add ViSA full-data enhancer training

## Summary

本计划把 ViSA 推荐实验路径从 few-shot rotation 切回全量数据：`FEW_SHOT_ROOT` 为空时只使用完整 `DATA_ROOT`，`RUN_MODE=full` 展开 ViSA 12 类，`MAX_SAMPLES=all` 覆盖所有 `train/good` normal images，再训练 unified base checkpoint、生成 hard samples、训练 enhancer，并用固定 beta 加 beta sweep 记录 baseline/enhanced 证据。

---

## Problem Frame

修改前，pipeline 代码已经能区分 full-data 和 few-shot：`FEW_SHOT_ROOT` 有值时替代 `DATA_ROOT` 并启用四向旋转；为空时回到 `DATA_ROOT` 和普通 normal images。但 README、实验文档和 ViSA env 模板仍把 ViSA 示例导向 few-shot，且 `configs/server_visa.yaml` / `configs/server_paths_visa.example.env` 默认 `MAX_SAMPLES=4`。这会让用户以为自己在跑 ViSA full run，实际 hard-sample/enhancer 只看了少量 normal images。

本计划的重点不是删除 few-shot，也不是改变 Dinomaly 主干结构，而是让 ViSA full-data 成为清晰、可复现、可证明 enhancer 有效性的推荐路径。

---

## Requirements

**Full-data ViSA behavior**

- R1. `FEW_SHOT_ROOT` 为空时，ViSA run 必须只使用 `DATA_ROOT` 作为 base training、hard samples、enhancer training 和 evaluation 的 effective root。
- R2. ViSA `RUN_MODE=full` 必须展开 12 个 ViSA 类，并且默认推荐配置必须使用所有 `train/good` normal images。
- R3. Full-data ViSA 不得启用 rotation views；rotation 只属于显式 few-shot path。
- R4. `MAX_SAMPLES=all` 必须在 smoke 和 full mode 都可解析，不能再次出现 `int("all")` 这类配置错误。

**Training and artifact reuse**

- R5. `CHECKPOINT_PATH` 为空时，ViSA full-data 必须先按 dataset/backbone/iters 查找 unified base checkpoint；找不到且 `BASE_TRAIN_IF_MISSING=true` 时训练新的 base checkpoint。
- R6. `BASE_FORCE_RETRAIN=true` 必须强制重训 ViSA full-data base checkpoint，避免用户想重跑全量实验时误复用旧 checkpoint。
- R7. Full-data enhancer 必须使用 `ENHANCER_EPOCHS`、`ENHANCER_HIDDEN_DIM` 和 `ENHANCER_LR`，不得被 few-shot override 污染。
- R8. Hard-sample cache 和 enhancer checkpoint 必须继续通过 dataset、categories、effective root、checkpoint、few-shot state 和 rotation angles 做兼容性校验。

**Evidence and operability**

- R9. ViSA full-data 推荐 env 必须把实验参数写在 `configs/server_paths_visa.env`，避免靠一次性 shell 前缀留下不可追踪配置。
- R10. Final eval 必须保留 baseline/enhanced image metrics 和 beta sweep evidence；enhancer 有效性判断以 image AUROC/AP/F1 为主，pixel metrics 仍来自 base Dinomaly anomaly map。
- R11. `effective_config.json` 和 `run_summary.json` 必须足以说明本次是 full-data 还是 few-shot、用了多少 base normal images、多少 normal views、base checkpoint 来源和 hard-sample target count。

---

## Key Technical Decisions

- **Full-data is the ViSA default path:** ViSA 文档和模板默认 `FEW_SHOT_ROOT=`，并把 few-shot 放到单独小节。这样用户不会因为模板里的 few-shot 示例误跑到 rotation path。
- **Use all normal images for full-data enhancer:** ViSA full-data 推荐 `MAX_SAMPLES=all`。Smoke mode 仍靠 `limit_per_category: 4` 控制数据规模，`all` 在 smoke 下只表示“使用 smoke 已索引到的所有 normal images”。
- **Keep checkpoint resolution, add clearer force-retrain semantics:** Full-data ViSA 保留 explicit checkpoint、checkpoint search、train-if-missing 的顺序；当用户要重新训练 base 时用 `BASE_FORCE_RETRAIN=true`，不需要手动删 checkpoint。
- **Keep few-shot overrides isolated:** `FEW_SHOT_*` 只在 `FEW_SHOT_ROOT` active 时生效。Full-data enhancer 只看普通 `ENHANCER_*`，避免同一个 env 文件里存在 few-shot knobs 时误影响全量实验。
- **Primary beta is fixed, sweep is evidence:** 推荐保守主 beta `0.05`，同时 sweep `0,0.01,0.05,0.1,0.5`。`diagnostic_best_beta` 只能作为诊断，不能当作无偏 final claim。

---

## High-Level Technical Design

```mermaid
flowchart TB
  A["configs/server_paths_visa.env"] --> B{"FEW_SHOT_ROOT set?"}
  B -->|no| C["ViSA full-data root = DATA_ROOT"]
  B -->|yes| D["Existing few-shot root path"]
  C --> E["No rotation views"]
  D --> F["0/90/180/270 rotation views"]
  E --> G["Resolve or train unified base checkpoint"]
  F --> H["Force run-local few-shot base checkpoint"]
  G --> I["Score all selected normal images"]
  H --> I
  I --> J["Generate hard_samples.pt + shards"]
  J --> K["Train enhancer"]
  K --> L["Final eval: baseline + enhanced + beta sweep"]
  L --> M["run_summary.json + effective_config.json + metrics"]
```

---

## Implementation Units

### U1. Make ViSA full-data the documented default

- **Goal:** Update ViSA docs and env template so full-data is the first-class path and few-shot is opt-in.
- **Requirements:** R1, R2, R3, R9
- **Dependencies:** None
- **Files:** `README.md`, `docs/EXPERIMENT_PLAN.md`, `configs/server_paths_visa.example.env`
- **Approach:** Change the ViSA section to instruct users to set `DATA_ROOT` to the preprocessed `VisA_pytorch/1cls` root, leave `FEW_SHOT_ROOT=` empty, set `RUN_MODE=full`, `MAX_SAMPLES=all`, `SEARCH_BUDGET=24`, `EVAL_BATCH_SIZE=32`, `EVAL_PIXEL_AUPRO=false`, and put beta settings in the env file. Move few-shot ViSA guidance into a clearly labeled optional subsection.
- **Patterns to follow:** Current README server sections and `docs/EXPERIMENT_PLAN.md` reporting notes that already emphasize env-file-backed experiments.
- **Test scenarios:** Documentation examples do not contain server-local paths, do not recommend inline env prefixes for tracked full-data ViSA runs, and show `FEW_SHOT_ROOT=` as empty in full-data mode.
- **Verification:** A reviewer can copy the template to `configs/server_paths_visa.env`, fill only server-local paths/device/output, and see a full-data run shape in the file.

### U2. Make `MAX_SAMPLES=all` safe and explicit for ViSA

- **Goal:** Ensure full-data ViSA can use all indexed normal images without crashing in smoke mode or silently falling back to four candidates.
- **Requirements:** R2, R4, R11
- **Dependencies:** U1
- **Files:** `configs/server_visa.yaml`, `llm_das_dinomaly/pipelines/server_mvtec.py`, `tests/test_config_and_mvtec.py`, `tests/test_server_pipeline.py`
- **Approach:** Make the ViSA hard-sample default full-data-friendly, then update `_resolve_max_samples()` so `all`, `none`, and `-1` resolve to an unbounded sentinel regardless of mode. The final target count should remain `min(len(dataset), max_samples)`, so smoke still uses only the smoke-indexed normal images.
- **Patterns to follow:** Existing `evaluation.limit_per_category` parsing accepts `all`; hard-sample summary already records `"all"` when the sentinel is used.
- **Test scenarios:** `MAX_SAMPLES=all` with `RUN_MODE=smoke` does not raise; `RUN_MODE=full` with fake ViSA uses every indexed normal image; numeric values still cap candidates; invalid strings still raise a clear error.
- **Verification:** Config and pipeline tests prove the resolver behavior without requiring real ViSA data.

### U3. Clarify full-data versus few-shot run identity

- **Goal:** Make run artifacts unambiguous about whether ViSA used full-data or few-shot behavior.
- **Requirements:** R1, R3, R8, R11
- **Dependencies:** U2
- **Files:** `llm_das_dinomaly/pipelines/server_mvtec.py`, `scripts/run_server_visa.sh`, `tests/test_server_pipeline.py`
- **Approach:** Add or tighten summary fields that distinguish `full_data` and `few_shot` mode: effective data root, configured full root, few-shot root, rotation angles, base normal image count, normal view count, hard-sample max/target counts, and checkpoint source. The runner should echo `<none>` for empty `FEW_SHOT_ROOT` and print enough full-data knobs to make server logs readable.
- **Patterns to follow:** Existing `effective_config`, `few_shot` summary block, runner `inline_overrides` logging, and hard-sample target count fields.
- **Test scenarios:** Full-data ViSA check stage reports `few_shot.active=false`, empty rotation angles, `num_base_normal_images == num_normal_images`, and `data_root == DATA_ROOT`; few-shot tests continue to report rotation views; runner metadata still records env-file keys and inline overrides.
- **Verification:** Fake ViSA tests can identify full-data mode from `run_summary.json` without reading terminal logs.

### U4. Exercise full-data ViSA base training and enhancer training

- **Goal:** Add behavioral coverage proving ViSA full-data can train or reuse base checkpoints, generate hard samples from all normal images, and train the full-data enhancer.
- **Requirements:** R5, R6, R7, R8
- **Dependencies:** U2, U3
- **Files:** `llm_das_dinomaly/pipelines/server_mvtec.py`, `tests/test_server_pipeline.py`
- **Approach:** Extend the existing MPDD/few-shot base-training tests with ViSA full-data cases. Use fake training and dummy wrapper hooks so tests assert control flow, arguments, and cache metadata without loading Dinomaly weights.
- **Patterns to follow:** `test_base_train_stage_invokes_training_when_checkpoint_missing`, `test_all_stage_trains_missing_mpdd_base_before_reusing_matching_artifacts`, and `test_few_shot_all_stage_trains_new_base_and_generates_rotated_hard_samples`.
- **Test scenarios:** Empty `CHECKPOINT_PATH` plus `BASE_TRAIN_IF_MISSING=true` invokes ViSA base training with all 12 classes in full mode; `BASE_FORCE_RETRAIN=true` skips compatible checkpoint search; full-data enhancer receives `ENHANCER_*` values even when `FEW_SHOT_*` values exist; generated hard-sample metadata has `few_shot=false` and `rotation_angles=[]`.
- **Verification:** Server pipeline tests show the full-data enhancer path uses the intended training budget and all indexed normal candidates.

### U5. Keep enhancer evidence mode tied to fixed full-data runs

- **Goal:** Make ViSA full-data runs useful for demonstrating enhancer effectiveness without selecting beta invisibly from one-off shell state.
- **Requirements:** R9, R10, R11
- **Dependencies:** U1, U3, U4
- **Files:** `README.md`, `docs/EXPERIMENT_PLAN.md`, `configs/server_paths_visa.example.env`, `tests/test_server_pipeline.py`
- **Approach:** Recommend `EVAL_FUSION_BETA=0.05`, `EVAL_FUSION_BETA_SWEEP=0,0.01,0.05,0.1,0.5`, and `EVAL_BETA_SELECTION_METRIC=image_auroc` in the ViSA env template. Documentation should state that fixed-beta fields are the primary result and sweep/best-beta files are diagnostic evidence. The plan preserves existing beta sweep artifact behavior instead of adding a second reporting system.
- **Patterns to follow:** Existing enhancer evidence section in README and `scripts/summarize_enhancer_evidence.py` artifact flow.
- **Test scenarios:** Full-data ViSA effective config records primary beta, sweep list, and selection metric; summary points to beta sweep artifacts when final enhanced eval runs; docs tell readers to compare image metrics for enhancer effect.
- **Verification:** Existing beta sweep tests continue to pass, and new ViSA config tests assert the recommended values land in `effective_config.json`.

### U6. Add guardrails for stale few-shot or small-sample configs

- **Goal:** Prevent the most likely operator mistakes when switching from few-shot back to full-data.
- **Requirements:** R1, R2, R7, R9, R11
- **Dependencies:** U1, U2, U3
- **Files:** `scripts/run_server_visa.sh`, `llm_das_dinomaly/pipelines/server_mvtec.py`, `tests/test_server_pipeline.py`, `README.md`
- **Approach:** Add lightweight warnings, not hard failures, for ambiguous cases: `RUN_MODE=full` with non-empty `FEW_SHOT_ROOT`, `RUN_MODE=full` with numeric `MAX_SAMPLES`, or inline overrides that shadow env-file values. Keep the pipeline permissive so smoke and debugging workflows still work.
- **Patterns to follow:** Existing `_warn()` behavior for cache mismatch and runner logging of `inline_overrides`.
- **Test scenarios:** Full-data intended env with `FEW_SHOT_ROOT=` emits no warning; non-empty `FEW_SHOT_ROOT` in ViSA full mode warns that few-shot root replaces full root; numeric `MAX_SAMPLES=4` in full mode warns that enhancer will not see all normal images; inline `EVAL_FUSION_BETA` is visible in metadata.
- **Verification:** Warning tests assert messages without changing successful run behavior.

---

## Scope Boundaries

- This plan does not remove few-shot rotation mode.
- This plan does not implement raw ViSA preprocessing from CSV splits.
- This plan does not modify `third_party/Dinomaly/`.
- This plan does not turn enhancer into a pixel-level model; pixel AUROC/AP/F1 still describe the base anomaly map.
- This plan does not introduce a validation split for unbiased beta selection.
- This plan does not require deleting old `enhancer.pt` or base checkpoints manually; cache context and force-retrain flags should control reuse.

### Deferred to Follow-Up Work

- Add a held-out validation protocol for choosing beta before final test-set reporting.
- Add multi-seed orchestration and paired statistical reporting for final paper-style claims.
- Add category-specific fusion fallback only after a validation rule exists.

---

## Risks And Dependencies

- **Full-data base training is slow:** ViSA full-data from scratch can be expensive. The plan keeps checkpoint search and force-retrain semantics explicit so users can choose reuse or retrain deliberately.
- **Enhancer gains may remain weak:** The plan improves evidence quality, not the underlying model guarantee. A fixed beta plus sweep can still show no benefit, which is valid evidence.
- **Template defaults can affect smoke runs:** Making `MAX_SAMPLES=all` safe in smoke mode is required before changing ViSA defaults.
- **Inline env overrides can still shadow files:** The runner already records inline overrides; this plan adds warnings and documentation, but cannot stop a user from exporting stale variables intentionally.
- **Cache invalidation may trigger recomputation:** Stronger full/few-shot identity checks may rebuild old artifacts. That is preferable to silently mixing full-data and few-shot outputs.

---

## Acceptance Examples

- AE1. Given `DATA_ROOT` points to a full preprocessed ViSA `1cls` root and `FEW_SHOT_ROOT=` is empty, when `RUN_MODE=full` runs, then the pipeline expands to all 12 ViSA classes and reports `few_shot.active=false`.
- AE2. Given `MAX_SAMPLES=all` and smoke mode indexes four candle normal images, when hard-sample generation starts, then it targets those four images without raising a parse error.
- AE3. Given full-data ViSA with empty `CHECKPOINT_PATH` and `BASE_TRAIN_IF_MISSING=true`, when no compatible checkpoint exists, then base training is invoked before hard-sample generation.
- AE4. Given both `ENHANCER_EPOCHS=30` and `FEW_SHOT_ENHANCER_EPOCHS=1` exist in the env file, when `FEW_SHOT_ROOT=` is empty, then full-data enhancer training uses 30 epochs.
- AE5. Given final enhanced eval runs with beta sweep enabled, when the evidence summary is inspected, then fixed-beta enhanced image metrics and diagnostic beta sweep metrics are both present.
- AE6. Given `RUN_MODE=full` and `MAX_SAMPLES=4`, when the ViSA runner starts, then it warns that the run is not using all normal images.

---

## Documentation And Operational Notes

- `configs/server_paths_visa.example.env` should be the canonical place for full-data ViSA values. Tracked experiments should not rely on shell-prefix overrides.
- Recommended ViSA full-data values should include `FEW_SHOT_ROOT=`, `RUN_MODE=full`, `MAX_SAMPLES=all`, `SEARCH_BUDGET=24`, `EVAL_BATCH_SIZE=32`, `EVAL_PIXEL_AUPRO=false`, `EVAL_FUSION_BETA=0.05`, and the conservative beta sweep grid.
- The README should state that `FEW_SHOT_ROOT` completely replaces `DATA_ROOT`; leaving it non-empty means the run is not full-data.
- The experiment plan should separate full-data ViSA claims from few-shot rotation claims so result tables do not mix the two settings.

---

## Sources And Research

- `llm_das_dinomaly/pipelines/server_mvtec.py` already owns dataset dispatch, `FEW_SHOT_ROOT` resolution, base checkpoint resolution, hard-sample generation, enhancer training, beta sweep eval, cache context, and `effective_config.json`.
- `llm_das_dinomaly/data/visa.py` defines the 12 ViSA classes and reuses the MVTec-like train/test loader contract.
- `configs/server_visa.yaml` defaulted hard-sample `max_samples` to `${MAX_SAMPLES:-4}`, which was the main full-data ambiguity to resolve.
- `configs/server_paths_visa.example.env`, `README.md`, and `docs/EXPERIMENT_PLAN.md` steered ViSA examples toward few-shot, even though the code could run full-data when `FEW_SHOT_ROOT` was empty.
- `tests/test_server_pipeline.py` already contains fake ViSA full-mode category expansion, few-shot rotation behavior, base checkpoint training flow, cache reuse, and enhancer training patterns to extend.
- Prior ViSA few-shot evidence showed only weak positive movement around `beta=0.05` and harmful behavior at larger fusion weights, so full-data recommendations should keep primary beta conservative and treat sweep-best beta as diagnostic.
