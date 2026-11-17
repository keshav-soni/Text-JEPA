"""Resolve stable experiment identities to the organized report layout.

Archive directories retain their original experiment names. Add new report
identities and their study-relative destinations to LAYOUT before publishing.
"""
from pathlib import Path

LAYOUT = {
    'agentg2_agenttraj_l_placement_translation_expansion':
        'dataset_preparation/placement_translation',
    'agentg2_agenttraj_l_training_expansion':
        'dataset_preparation/unchanged_commands',
    'expanded_corpus_1000_updates_horizon_mean_sigreg_50':
        'sigreg_sweep_expanded_corpus_horizon_mean/runs/updates_1000_weight_50',
    'expanded_corpus_1000_updates_sigreg_50':
        'original_vs_expanded_corpus/runs/expanded_corpus',
    'expanded_corpus_3000_updates_horizon_mean_sigreg_100':
        'sigreg_sweep_expanded_corpus_horizon_mean/runs/updates_3000_weight_100',
    'expanded_corpus_3000_updates_horizon_mean_sigreg_50':
        'sigreg_sweep_expanded_corpus_horizon_mean/runs/updates_3000_weight_50',
    'expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison':
        'sigreg_sweep_expanded_corpus_horizon_mean/comparison',
    'expanded_corpus_3000_updates_horizon_mean_sigreg_75':
        'sigreg_sweep_expanded_corpus_horizon_mean/runs/updates_3000_weight_75',
    'expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison':
        'state_dimension_predictor_capacity/comparison',
    'expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50':
        'state_dimension_predictor_capacity/runs/state_768_predictor_1024',
    'full_corpus_1000_updates_sigreg_1':
        'sigreg_sweep_original_corpus/runs/weight_1',
    'full_corpus_1000_updates_sigreg_10':
        'sigreg_sweep_original_corpus/runs/weight_10',
    'full_corpus_1000_updates_sigreg_10_25_50_comparison':
        'sigreg_sweep_original_corpus/comparisons/weights_1_10_25_50',
    'full_corpus_1000_updates_sigreg_10_batch_128':
        'batch_size_comparison/runs/batch_128',
    'full_corpus_1000_updates_sigreg_10_batch_64_128_comparison':
        'batch_size_comparison/comparison',
    'full_corpus_1000_updates_sigreg_25':
        'sigreg_sweep_original_corpus/runs/weight_25',
    'full_corpus_1000_updates_sigreg_50':
        'sigreg_sweep_original_corpus/runs/weight_50',
    'full_corpus_1000_updates_sigreg_comparison':
        'sigreg_sweep_original_corpus/comparisons/weights_1_vs_10',
    'linear_state_probes_expanded_corpus_sigreg_50':
        'original_vs_expanded_corpus/runs/expanded_corpus/probes',
    'linear_state_probes_holding_receptacle_sigreg_10':
        'sigreg_sweep_original_corpus/runs/weight_10/probes',
    'linear_state_probes_holding_receptacle_sigreg_10_25_50':
        'sigreg_sweep_original_corpus/comparisons/weights_1_10_25_50/probes',
    'linear_state_probes_holding_receptacle_sigreg_25':
        'sigreg_sweep_original_corpus/runs/weight_25/probes',
    'linear_state_probes_holding_receptacle_sigreg_50':
        'sigreg_sweep_original_corpus/runs/weight_50/probes',
    'linear_state_probes_original_and_expanded_corpus':
        'original_vs_expanded_corpus/comparison/probes/with_original_sigreg_sweep',
    'linear_state_probes_original_vs_expanded_corpus_sigreg_50':
        'original_vs_expanded_corpus/comparison/probes',
    'lr_batch_sigreg_weights_1_10':
        'learning_rate_batch_size_sigreg_sweep/comparison',
    'lr_batch_sigreg_weights_1_10_lr_1e-3_batch_32_sigreg_1':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_1e-3_batch_32_weight_1',
    'lr_batch_sigreg_weights_1_10_lr_1e-3_batch_32_sigreg_10':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_1e-3_batch_32_weight_10',
    'lr_batch_sigreg_weights_1_10_lr_1e-3_batch_64_sigreg_1':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_1e-3_batch_64_weight_1',
    'lr_batch_sigreg_weights_1_10_lr_1e-3_batch_64_sigreg_10':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_1e-3_batch_64_weight_10',
    'lr_batch_sigreg_weights_1_10_lr_3e-4_batch_32_sigreg_1':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_3e-4_batch_32_weight_1',
    'lr_batch_sigreg_weights_1_10_lr_3e-4_batch_32_sigreg_10':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_3e-4_batch_32_weight_10',
    'lr_batch_sigreg_weights_1_10_lr_3e-4_batch_64_sigreg_1':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_3e-4_batch_64_weight_1',
    'lr_batch_sigreg_weights_1_10_lr_3e-4_batch_64_sigreg_10':
        'learning_rate_batch_size_sigreg_sweep/runs/lr_3e-4_batch_64_weight_10',
    'original_vs_expanded_corpus_1000_updates_sigreg_50':
        'original_vs_expanded_corpus/comparison',
    'public_trajectory_source_audit':
        'dataset_preparation/source_audit',
    'single_token_qwen3_4b_frozen_roberta_current_only_pilot':
        'observation_reconstruction/runs/frozen_roberta_current_only',
    'single_token_qwen3_4b_frozen_roberta_vs_wm_current_reconstruction':
        'observation_reconstruction/comparison',
    'single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot':
        'observation_reconstruction/runs/world_model_current_and_future',
}


def result_relative_path(experiment):
    """Return a report's path beneath alfworld/text-jepa.

    Unmapped names remain supported for historical exporters and temporary studies.
    """
    return LAYOUT.get(str(experiment), str(experiment))


def result_path(results_root, experiment):
    return Path(results_root) / 'alfworld/text-jepa' / result_relative_path(experiment)


def result_experiment(folder):
    """Recover the stable archive identity from an organized report directory."""
    folder = Path(folder)
    for experiment, relative in LAYOUT.items():
        if folder.as_posix().endswith('/alfworld/text-jepa/' + relative):
            return experiment
    return folder.name


def result_archive_path(folder):
    folder = Path(folder)
    for base in folder.parents:
        if base.name == 'text-jepa' and base.parent.name == 'alfworld':
            return base.parent.parent / 'archive/alfworld/text-jepa' / result_experiment(folder)
    raise ValueError(f'Not an ALFWorld Text-JEPA report: {folder}')
