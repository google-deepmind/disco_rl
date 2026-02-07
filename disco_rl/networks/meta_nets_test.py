"""Regression tests for tracer compatibility in DiscoRL meta networks."""

import unittest

from dm_env import specs
import jax
import jax.numpy as jnp
import numpy as np

from disco_rl import agent as agent_lib
from disco_rl import types


class MetaNetsTracerCompatibilityTest(unittest.TestCase):

  def test_learner_step_is_jittable(self):
    batch_size = 2
    rollout_len = 4

    settings = agent_lib.get_settings_disco()
    obs_spec = {'observation': specs.Array(shape=(5,), dtype=np.float32)}
    action_spec = specs.BoundedArray((), np.int32, 0, 2)
    agent = agent_lib.Agent(
        agent_settings=settings,
        single_observation_spec=obs_spec,
        single_action_spec=action_spec,
        batch_axis_name=None,
    )

    rng = jax.random.PRNGKey(0)
    rng, learner_rng, actor_rng, step_rng = jax.random.split(rng, 4)
    learner_state = agent.initial_learner_state(learner_rng)
    actor_state = agent.initial_actor_state(actor_rng)
    update_rule_params, _ = agent.update_rule.init_params(jax.random.PRNGKey(1))

    obs = jax.tree.map(
        lambda spec: jnp.zeros((batch_size,) + spec.shape, dtype=spec.dtype), obs_spec
    )
    timestep = types.EnvironmentTimestep(
        observation=obs,
        step_type=jnp.zeros((batch_size,), dtype=jnp.int32),
        reward=jnp.zeros((batch_size,), dtype=jnp.float32),
    )
    actor_timestep, _ = agent.actor_step(
        learner_state.params, step_rng, timestep, actor_state
    )
    rollout = types.ActorRollout.from_timestep(
        jax.tree.map(
            lambda x: jnp.zeros((rollout_len,) + x.shape, dtype=x.dtype),
            actor_timestep,
        )
    )

    @jax.jit
    def _step(rng, rollout, learner_state, actor_state, update_rule_params):
      next_learner_state, _, metrics = agent.learner_step(
          rng,
          rollout,
          learner_state,
          actor_state,
          update_rule_params,
          False,
      )
      return next_learner_state.params, metrics['total_loss']

    params, loss = _step(rng, rollout, learner_state, actor_state, update_rule_params)
    params = jax.device_get(jax.tree.map(jnp.asarray, params))
    loss = np.asarray(jax.device_get(loss))
    self.assertTrue(np.isfinite(loss).all())
    self.assertTrue(len(jax.tree.leaves(params)) > 0)


if __name__ == '__main__':
  unittest.main()
