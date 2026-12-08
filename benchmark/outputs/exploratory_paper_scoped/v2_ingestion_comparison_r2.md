# Experimental V2 Ingestion & Chunking Structural Comparison

> **Scope Notice:** This report compares structural parsing and chunking outputs only (no retrieval, reranking, or official Gate 1 evaluation was executed).

## 1. Summary Table (V1 vs. V2 at `chunk_size=500`, `chunk_overlap=75`)

| Paper | V1 Unique Secs (Blocks) | V2 Unique Sec/Sub (Blocks) | V1 Appendix / Ref Blocks | V2 Appendix / Ref Blocks | V1 Chunks | V2 Chunks | V1 Words (min/med/mean/max) | V2 Words (min/med/mean/max) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `2111.08647` | 12 (23) | 34 (42) | 0 / 3 | 2 / 2 | 26 | 42 | 8/178/217.6/502 | 6/113/126.1/389 |
| `2212.10535` | 6 (30) | 32 (53) | 0 / 16 | 10 / 12 | 51 | 67 | 29/358/369.5/502 | 12/251/270.1/500 |
| `2305.13062` | 10 (20) | 18 (27) | 2 / 2 | 1 / 2 | 32 | 37 | 30/411/347.6/502 | 28/302/291.7/500 |
| `2402.01149` | 10 (19) | 14 (24) | 0 / 2 | 0 / 2 | 26 | 29 | 8/248/282.4/502 | 6/226/245.4/500 |
| `2402.02998` | 12 (27) | 28 (43) | 5 / 4 | 9 / 4 | 35 | 46 | 12/331/304.5/502 | 10/188/220.2/500 |

## 2. Key Structural Spot-Checks

### `2111.08647` Recognized Subsections & Appendices (21 unique)
- `appendix:a_1_model_integration_detection_label`
- `appendix:a_other_implementations`
- `baselines:4_1_mislabeled_deletion_y`
- `baselines:4_2_data_augmentation_x`
- `baselines:4_3_definition_augmentation_metadata`
- `dataclue_overview:3_1_task_definition`
- `dataclue_overview:3_2_task_building_process`
- `dataclue_overview:3_3_characteristics_of_task`
- `dataclue_overview:3_4_dataset_description`
- `dataclue_overview:3_5_dataclue_toolkit`
- `experiments:5_1_implementation_details`
- `experiments:5_2_1_parameter_analysis`
- `experiments:5_2_2_combination_analysis`
- `experiments:5_2_experiment_results`
- `label_correction_evaluation_we_get_75_35:6_3_discussions`
- `label_correction_methods:6_1_1_annotation_settings`
- `label_correction_methods:6_1_2_annotation_in_dataclue`
- `label_correction_methods:6_1_human_in_the_loop_pipeline`
- `methods:6_2_training_dynamic_informed_label`
- `related_work:2_1_data_centric_ai`
- `related_work:2_2_related_benchmarks`

### `2212.10535` Recognized Subsections & Appendices (20 unique)
- `appendix:a_1_math_word_problem_solving`
- `appendix:a_2_theorem_proving`
- `appendix:a_3_geometry_problem_solving`
- `appendix:a_4_math_question_answering`
- `appendix:a_5_other_quantitative_problems`
- `appendix:a_mathematical_reasoning_datasets`
- `discussion_and_findings:6_1_analysis_of_benchmarks`
- `discussion_and_findings:6_2_analysis_of_deep_learning_methods`
- `future_work:7_1_generalization_and_robustness`
- `future_work:7_2_trustworthy_reasoning`
- `future_work:7_3_learning_from_feedback`
- `future_work:7_4_multi_modal_mathematical_reasoning`
- `in_context_learning_for_mathematical:5_1_in_context_example_selection`
- `in_context_learning_for_mathematical:5_2_high_quality_reasoning_chains`
- `neural_networks_for_mathematical:3_1_seq2seq_based_networks_for_math`
- `neural_networks_for_mathematical:3_2_graph_based_networks_for_math`
- `neural_networks_for_mathematical:3_3_attention_based_networks_for_math`
- `neural_networks_for_mathematical:3_4_other_neural_networks_for_math`
- `pre_trained_language_models_for:4_1_self_supervised_learning_for_math`
- `pre_trained_language_models_for:4_2_task_specific_fine_tuning_for_math`

### `2402.02998` Recognized Subsections & Appendices (16 unique)
- `appendix:a_1_proof_of_proposition_1`
- `appendix:a_2_proof_of_theorem_2`
- `appendix:a_convergence_analysis`
- `appendix:b_experimental_details`
- `appendix:c_additional_experiment`
- `experiments:5_1_baselines_and_evaluation`
- `experiments:5_2_imposing_an_explicit_bias_during_training`
- `experiments:5_3_multi_task_learning`
- `experiments:5_4_joint_training_on_two_datasets`
- `experiments:5_5_role_of_the_ema`
- `the_bloop_algorithm:2_1_full_batch_setting_and_main_intuition`
- `the_bloop_algorithm:2_2_stochastic_extension_for_large_scale_problems`
- `the_bloop_algorithm:2_3_extension_to_multi_level_hierarchical_optimization`
- `theoretical_analysis:3_1_approximate_stationary_points_of_bloop`
- `theoretical_analysis:3_2_convergence_of_stochastic_bloop`
- `theoretical_analysis:3_3_conditioning_compared_to_regularization_method`
