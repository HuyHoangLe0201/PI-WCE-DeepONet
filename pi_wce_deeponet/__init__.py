"""PI-WCE-DeepONet: Label-Free Physics-Informed Wiener-Chaos Deep Operator Network."""

from src.models import ModifiedMLP, PIWCEDeepONet
from src.solvers import (
    compute_wce_statistics,
    sample_periodic_initial_conditions,
    solve_deterministic_advection_diffusion,
    solve_exact_wce_advection_diffusion,
    solve_mc_advection_diffusion,
    solve_mc_allen_cahn_1d,
    solve_mc_burgers_1d,
)
from src.training import (
    aggregate_wce_residual_loss,
    compute_advection_diffusion_wce_loss,
    compute_allen_cahn_wce_loss,
    compute_burgers_wce_loss,
    compute_semilinear_spde_wce_loss,
    compute_spatial_covariance,
    evaluate_prediction_vs_reference,
    mean_wasserstein_1,
    predict_moments,
    reconstruct_wce_samples,
    relative_l2_error,
)
from src.utils import load_config, resolve_device, set_seed
from src.wce import (
    MultiIndexSet,
    WickTripleProduct,
    eval_cosine_antiderivative,
    eval_cosine_basis,
    eval_normalized_hermite_1d,
    eval_spacetime_basis,
    eval_spatial_fourier_basis,
    eval_wick_hermite_basis,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ModifiedMLP",
    "PIWCEDeepONet",
    "MultiIndexSet",
    "WickTripleProduct",
    "eval_cosine_basis",
    "eval_cosine_antiderivative",
    "eval_normalized_hermite_1d",
    "eval_wick_hermite_basis",
    "eval_spatial_fourier_basis",
    "eval_spacetime_basis",
    "aggregate_wce_residual_loss",
    "compute_semilinear_spde_wce_loss",
    "compute_advection_diffusion_wce_loss",
    "compute_burgers_wce_loss",
    "compute_allen_cahn_wce_loss",
    "predict_moments",
    "compute_wce_statistics",
    "compute_spatial_covariance",
    "reconstruct_wce_samples",
    "relative_l2_error",
    "mean_wasserstein_1",
    "evaluate_prediction_vs_reference",
    "sample_periodic_initial_conditions",
    "solve_deterministic_advection_diffusion",
    "solve_exact_wce_advection_diffusion",
    "solve_mc_advection_diffusion",
    "solve_mc_burgers_1d",
    "solve_mc_allen_cahn_1d",
    "load_config",
    "resolve_device",
    "set_seed",
]
