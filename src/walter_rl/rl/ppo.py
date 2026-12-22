"""PPO runner settings for rsl-rl 5.4."""

from __future__ import annotations

from walter_rl.rl.action_noise import (
  INIT_STD_HIP,
  INIT_STD_KNEE,
  INIT_STD_TUMBLE,
  INIT_STD_WAIST,
  INIT_STD_WHEEL,
  PER_ACTION_GAUSSIAN,
  distribution_stds,
)
from walter_rl.tasks.velocity.config.walter_fs.action_spaces import DEFAULT_ACTION_SPACE
from walter_rl.tasks.velocity.mdp.teacher_schedule import STEPS_PER_ITER

_ACTOR_HIDDEN = (512, 256, 128)
_TEACHER_STEPS = 64
_TEACHER_ENTROPY = 0.005


def walter_ppo_runner_cfg(
  *,
  max_iterations: int,
  experiment_name: str = "walter_fs_velocity",
  save_interval: int = 50,
  clip_actions: float | None = None,
  hidden_dims: tuple[int, ...] = _ACTOR_HIDDEN,
  critic_hidden_dims: tuple[int, ...] | None = None,
  num_steps_per_env: int = _TEACHER_STEPS,
  entropy_coef: float = _TEACHER_ENTROPY,
  distribution: str = "gaussian",
) -> dict:
  """Build the dict ``OnPolicyRunner`` reads for the WaLTER velocity task.

  Actor and critic are separate MLPs. Metrics go to TensorBoard under the
  run log directory. ``rnd_cfg`` is present and empty because the rsl-rl 5.4
  runner indexes that key every iteration.
  """
  critic_dims = hidden_dims if critic_hidden_dims is None else critic_hidden_dims
  return {
    "seed": 42,
    "num_steps_per_env": num_steps_per_env,
    "max_iterations": max_iterations,
    "save_interval": save_interval,
    "experiment_name": experiment_name,
    "run_name": "",
    "logger": "tensorboard",
    "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
    "clip_actions": clip_actions,
    "upload_model": False,
    "check_for_nan": True,
    "actor": _mlp_cfg(
      stochastic=True, hidden_dims=hidden_dims, distribution=distribution
    ),
    "critic": _mlp_cfg(stochastic=False, hidden_dims=critic_dims),
    "algorithm": {
      "class_name": "PPO",
      "num_learning_epochs": 5,
      "num_mini_batches": 4,
      "learning_rate": 1.0e-3,
      "schedule": "adaptive",
      "gamma": 0.99,
      "lam": 0.95,
      "entropy_coef": entropy_coef,
      "desired_kl": 0.01,
      "max_grad_norm": 1.0,
      "value_loss_coef": 1.0,
      "use_clipped_value_loss": True,
      "clip_param": 0.2,
      "normalize_advantage_per_mini_batch": False,
      "optimizer": "adam",
      "share_cnn_encoders": False,
      "rnd_cfg": None,
      "symmetry_cfg": None,
    },
  }


def _mlp_cfg(
  *,
  stochastic: bool,
  hidden_dims: tuple[int, ...],
  distribution: str = "gaussian",
) -> dict:
  """One MLPModel entry. The critic has no action distribution."""
  cfg = {
    "class_name": "MLPModel",
    "hidden_dims": hidden_dims,
    "activation": "elu",
    "obs_normalization": True,
  }
  if stochastic:
    cfg["distribution_cfg"] = _distribution_cfg(distribution)
  return cfg


def _distribution_cfg(distribution: str) -> dict:
  """Action distribution for the actor.

  The 11-D vector is what a freshly built teacher already has, so a default
  overlay writes the same ``init_std`` and ``std_min``.
  """
  if distribution == "gaussian":
    init_std, std_min = distribution_stds(
      DEFAULT_ACTION_SPACE,
      INIT_STD_HIP,
      INIT_STD_KNEE,
      INIT_STD_TUMBLE,
      INIT_STD_WAIST,
      INIT_STD_WHEEL,
    )
    return {
      "class_name": PER_ACTION_GAUSSIAN,
      "init_std": init_std,
      "std_min": std_min,
      "std_type": "scalar",
    }
  raise ValueError(f"Unknown action distribution: {distribution}")


_PRIVILEGED_ACTOR_CLASS = "walter_rl.rl.privileged_actor:PrivilegedTeacherModel"
_PRIVILEGED_LATENT_DIM = 32
_PRIVILEGED_ENCODER_HIDDEN = (256, 128)


def privileged_teacher_ppo_runner_cfg(
  *,
  max_iterations: int,
  experiment_name: str = "walter_fs_privileged_teacher",
  save_interval: int = 50,
  clip_actions: float | None = None,
) -> dict:
  """PPO config for the privileged teacher.

  Same optimizer, entropy, and Gaussian settings as ``walter_ppo_runner_cfg``.
  Rollout length is :data:`~walter_rl.tasks.velocity.mdp.teacher_schedule.STEPS_PER_ITER`
  env steps (1 s at 50 Hz) so the column gate and COT schedule track PPO
  iterations. Discount is 0.99 and GAE lambda is 0.95. The actor encodes
  ``privileged`` to a 32-D latent.
  The actor reads clean ``proprio`` plus the privileged latent. The critic
  stays ``MLPModel`` on that same ``proprio`` plus the raw privileged vector.
  ``rnd_cfg`` and ``symmetry_cfg`` stay unset.
  """
  cfg = walter_ppo_runner_cfg(
    max_iterations=max_iterations,
    experiment_name=experiment_name,
    save_interval=save_interval,
    clip_actions=clip_actions,
    hidden_dims=_ACTOR_HIDDEN,
    critic_hidden_dims=_ACTOR_HIDDEN,
    num_steps_per_env=STEPS_PER_ITER,
    entropy_coef=_TEACHER_ENTROPY,
    distribution="gaussian",
  )
  cfg["obs_groups"] = {
    "actor": ["proprio", "privileged"],
    "critic": ["proprio", "privileged"],
  }
  cfg["actor"]["class_name"] = _PRIVILEGED_ACTOR_CLASS
  cfg["actor"]["latent_dim"] = _PRIVILEGED_LATENT_DIM
  cfg["actor"]["encoder_hidden_dims"] = _PRIVILEGED_ENCODER_HIDDEN
  cfg["actor"]["proprio_group"] = "proprio"
  cfg["actor"]["privileged_group"] = "privileged"
  # The runner's per-step NaN scan forces a host sync. Rewards already
  # replace non-finite values, so the scan is not what keeps the rollout valid.
  cfg["check_for_nan"] = False
  return cfg
