import collections
import copy
import numbers

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from jax.tree_util import tree_flatten
from jax.tree_util import tree_unflatten

from carfac.jax import carfac as carfac_jax
from carfac.np import carfac as carfac_np


class CarfacJaxTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # The default tolerance used in `assertAlmostEqual` etc.
    self.default_delta = 1e-6

  @parameterized.named_parameters(
      # Expected results are specified relative to the magnitude of the input.
      dict(
          testcase_name='1_iteration',
          iterations=1,
          expected=[
              600.4e0,
              600.3001e3,
              600.3001e6,
              600.3001e9,
              600.3001e12,
              0.9001e15,
          ],
      ),
      dict(
          testcase_name='2_iteration',
          iterations=2,
          expected=[
              360420.22e0,
              360360.21007e3,
              360360.21006001e6,
              360360.21006001e9,
              720.21006001e12,
              0.87012001e15,
          ],
      ),
      dict(
          testcase_name='3_iteration',
          iterations=3,
          expected=[
              216360294.130e0,
              216324270.141049e3,
              216324270.13504501e6,
              540270.135045009001e9,
              774.171045009001e12,
              0.855129015001e15,
          ],
      ),
  )
  def test_spatial_smooth(self, iterations: int, expected: list[float]):
    fir = [0.1, 0.3, 0.6]
    hypers = carfac_jax.AgcHypers(
        # Required parameters that are unused in `spatial_smooth`.
        n_ch=1,
        n_agc_stages=1,
        # Spatial smoothing parameters.
        agc_spatial_iterations=iterations,
        # Only 3-tap is supported.
        agc_spatial_n_taps=3,
    )
    weights = carfac_jax.AgcWeights(agc_spatial_fir=fir)

    # [1e0, 1e3, 1e6, 1e9, 1e12, 1e15]
    state = 1e3 ** jnp.arange(6)
    smoothed = carfac_jax.spatial_smooth_jit(hypers, weights, state)

    # The floating point error is approximately proportional to the number of
    # iterations.
    chex.assert_trees_all_close_ulp(
        smoothed, jnp.array(expected, dtype=float), maxulp=iterations
    )

  def test_post_init_syn_params(self):
    # We add this test since SynDesignParameters contains a __post_init__ that
    # we want to make sure does not interfere.
    syn = carfac_jax.SynDesignParameters()
    treedef, leaves = tree_flatten(syn)
    reconstituted_syn = tree_unflatten(leaves, treedef)
    self.assertLess(
        jnp.max(abs(syn.healthy_n_fibers - reconstituted_syn.healthy_n_fibers)),
        self.default_delta,
    )

  def test_hypers_hash(self):
    # Tests hyperparameter objects can be hashed. This is needed by `jax.jit`
    # because hyperparameters are tagged `static`.
    hypers = carfac_jax.CarfacHypers()
    hypers.ears = [
        carfac_jax.EarHypers(
            n_ch=0,
            pole_freqs=jnp.array([]),
            max_channels_per_octave=0.0,
            car=carfac_jax.CarHypers(),
            agc=[
                carfac_jax.AgcHypers(n_ch=1, n_agc_stages=2),
                carfac_jax.AgcHypers(n_ch=1, n_agc_stages=2),
            ],
            ihc=carfac_jax.IhcHypers(n_ch=1, ihc_style=1),
            syn=carfac_jax.SynHypers(),
        )
    ]
    h1 = hash(hypers)
    hypers.ears[0].car.n_ch += 1
    h2 = hash(hypers)
    self.assertNotEqual(h1, h2)
    hypers.ears[0].agc[1].reverse_cumulative_decimation += 1
    h3 = hash(hypers)
    self.assertNotEqual(h2, h3)
    hypers.ears[0].ihc.ihc_style = 2
    h4 = hash(hypers)
    self.assertNotEqual(h3, h4)

    hypers_copy1 = copy.deepcopy(hypers)
    hypers.ears[0].car.linear_car = not hypers.ears[0].car.linear_car
    self.assertNotEqual(hypers, hypers_copy1)
    self.assertEqual(hypers, hypers)

  def container_comparison(self, left_side, right_side, exclude_keys=None):
    """Compare all the non private keys of the left side to the right side.

    Note that this doesn't compare all keys on the right, just all those on
    left, excluding those that are listed in exclude keys. By default all
    non private keys are checked.

    The equality assertion is checked using knowledge of the types in sequences
    and elsewhere.

    Args:
      left_side: A carfac jax container with fields to check. All non private
        keys are checked from this side.
      right_side: Second container, only those specified in left are checked for
        equality.
      exclude_keys: Keys to exclude.
    """
    right_items = vars(right_side)
    for right_key in right_items.keys():
      logging.info('key on right is %s', right_key)

    for k, item in vars(left_side).items():
      logging.info('looking at key %s', k)
      if k.startswith('__') or (exclude_keys is not None and k in exclude_keys):
        continue
      if isinstance(item, jnp.ndarray) and item.size == 0:
        # This is a "not initialized array" and we check that it is not
        # present on right hand side.
        self.assertNotIn(k, right_items, 'failed comparison on k %s' % (k))
      elif (
          isinstance(item, jnp.ndarray) and item.size == 1 and item.item() == 0
      ):
        self.assertTrue(
            k not in right_items or right_items[k] == 0,
            'failed comparison on k %s' % (k),
        )
      elif (
          isinstance(item, collections.abc.Sequence)
          or hasattr(item, '__len__')
          and not (isinstance(item, jnp.ndarray) and item.size == 1)
      ):
        self.assertSequenceAlmostEqual(
            item,
            getattr(right_side, k),
            delta=self.default_delta,
            msg='failed comparison on key item %s' % (k),
        )
      elif isinstance(item, numbers.Integral):
        # for Integers, no approximation.
        self.assertEqual(
            item,
            getattr(right_side, k),
            msg='failed comparison on key item %s' % (k),
        )
      else:
        self.assertAlmostEqual(
            item,
            getattr(right_side, k),
            delta=self.default_delta,
            msg='failed comparison on key item %s' % (k),
        )

  @parameterized.parameters(
      ['just_hwr', 'one_cap', 'two_cap', 'two_cap_with_syn']
  )
  def test_equal_design(self, ihc_style):
    # Test: the designs are similar.
    cfp = carfac_np.design_carfac(ihc_style=ihc_style)
    carfac_np.carfac_init(cfp)
    cfp.ears[0].car_coeffs.linear = False

    params_jax = carfac_jax.CarfacDesignParameters()
    params_jax.ears[0].ihc.ihc_style = ihc_style
    params_jax.ears[0].car.linear_car = False
    hypers_jax, weights_jax, state_jax = carfac_jax.design_and_init_carfac(
        params_jax
    )

    self.assertEqual(params_jax.fs, cfp.fs)
    self.assertEqual(params_jax.n_ears, cfp.n_ears)

    for ear_idx, ear_params_np in enumerate(cfp.ears):
      # In Jax, mix coeffs is held as a union, but not in numpy.
      self.container_comparison(
          params_jax.ears[ear_idx].agc,
          cfp.agc_params,
          exclude_keys={'agc_mix_coeffs'},
      )
      self.assertAlmostEqual(
          cfp.agc_params.agc_mix_coeff,
          params_jax.ears[ear_idx].agc.agc_mix_coeffs,
          delta=self.default_delta,
      )
      # In jax world, linear car and delay buffer are in both params and
      # hypers, but we only check in one.
      self.container_comparison(
          params_jax.ears[ear_idx].car,
          cfp.car_params,
          exclude_keys={'use_delay_buffer', 'linear_car'},
      )

      self.container_comparison(
          hypers_jax.ears[ear_idx].car,
          ear_params_np.car_coeffs,
          exclude_keys={'linear_car'},
      )
      # Linear car is named differently in plain numpy,
      self.assertEqual(
          ear_params_np.car_coeffs.linear,
          hypers_jax.ears[ear_idx].car.linear_car,
      )
      self.container_comparison(
          state_jax.ears[ear_idx].car, ear_params_np.car_state
      )
      self.container_comparison(
          weights_jax.ears[ear_idx].car, ear_params_np.car_coeffs
      )
      self.container_comparison(
          weights_jax.ears[ear_idx].ihc, ear_params_np.ihc_coeffs
      )
      self.container_comparison(
          hypers_jax.ears[ear_idx].ihc,
          ear_params_np.ihc_coeffs,
          exclude_keys={'ihc_style'},
      )
      self.assertEqual(
          ear_params_np.ihc_coeffs.ihc_style,
          hypers_jax.ears[ear_idx].ihc.ihc_style,
      )

      self.container_comparison(
          state_jax.ears[ear_idx].ihc,
          ear_params_np.ihc_state,
          exclude_keys='lpf2_state',
      )

      if ear_params_np.ihc_coeffs.ihc_style == 1:
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear_idx].ihc.lpf2_state,
            ear_params_np.ihc_state.lpf2_state,
            delta=1e-5,  # Low precision.
        )

      self.assertEqual(cfp.fs, params_jax.fs)

      # Ihc params very specific for one cap, only a subset is used, so for
      # now we only check these one by one. We could add tests for 2 cap
      # similarly.
      if ihc_style == 'two_cap_with_syn':
        # on the numpy side, we keep the IHC as two cap name.
        self.assertEqual('two_cap', cfp.ihc_params.ihc_style)
        self.assertEqual(
            'two_cap_with_syn', params_jax.ears[ear_idx].ihc.ihc_style
        )
      else:
        self.assertEqual(
            cfp.ihc_params.ihc_style, params_jax.ears[ear_idx].ihc.ihc_style
        )

      if ihc_style != 'just_hwr':
        self.assertEqual(
            cfp.ihc_params.tau_in, params_jax.ears[ear_idx].ihc.tau_in
        )
        self.assertEqual(
            cfp.ihc_params.tau_lpf, params_jax.ears[ear_idx].ihc.tau_lpf
        )
        self.assertEqual(
            cfp.ihc_params.tau_out, params_jax.ears[ear_idx].ihc.tau_out
        )
      self.assertAlmostEqual(
          cfp.max_channels_per_octave,
          hypers_jax.ears[ear_idx].max_channels_per_octave,
          delta=1e-5,  # Low precision.
      )
      self.assertEqual(cfp.n_ch, hypers_jax.ears[ear_idx].n_ch)
      self.assertEqual(cfp.n_ears, params_jax.n_ears)
      self.assertSequenceAlmostEqual(
          cfp.pole_freqs,
          hypers_jax.ears[ear_idx].pole_freqs,
          delta=self.default_delta,
      )
      self.container_comparison(
          weights_jax.ears[ear_idx].car, ear_params_np.car_coeffs
      )

      if ihc_style == 'two_cap_with_syn':
        self.container_comparison(
            weights_jax.ears[ear_idx].syn,
            ear_params_np.syn_coeffs,
            exclude_keys=['n_fibers', 'v_widths', 'v_halfs'],
        )
        # Compare 2D arrays and computed rest properties explicitly.
        for key in (
            'n_fibers',
            'v_widths',
            'v_halfs',
            'spont_p',
            'res_lpf_inits',
            'spont_sub',
        ):
          jax_value = getattr(weights_jax.ears[ear_idx].syn, key)
          np_value = getattr(ear_params_np.syn_coeffs, key)
          self.assertEqual(jax_value.shape, np_value.shape, msg=key)
          self.assertLess(
              jnp.max(jnp.abs(jax_value - np_value)),
              self.default_delta,
              msg=key,
          )

      # Test AGC parameters for each stage.
      for stage_idx, ear_agc_coeffs_np in enumerate(ear_params_np.agc_coeffs):
        logging.info('running stage idx %d', stage_idx)
        self.container_comparison(
            weights_jax.ears[ear_idx].agc[stage_idx], ear_agc_coeffs_np
        )

        # reverse_cumulative_decimation and _max_cumulative_decimation are
        # exclusive to the JAX implementation.
        self.container_comparison(
            hypers_jax.ears[ear_idx].agc[stage_idx],
            ear_agc_coeffs_np,
            exclude_keys={
                'reverse_cumulative_decimation',
                'max_cumulative_decimation',
            },
        )
        self.container_comparison(
            state_jax.ears[ear_idx].agc[stage_idx],
            ear_params_np.agc_state[stage_idx],
        )

  @parameterized.product(
      random_seed=[x for x in range(5)],
      ihc_style=['one_cap', 'two_cap', 'two_cap_with_syn'],
  )
  def test_chunked_naps_same_as_jit(self, random_seed, ihc_style):
    """Tests whether `run_segment` produces the same results as np version."""
    # Inits JAX version
    params_jax = carfac_jax.CarfacDesignParameters()
    params_jax.ears[0].ihc.ihc_style = ihc_style
    params_jax.ears[0].car.linear_car = False
    hypers_jax, weights_jax, state_jax = carfac_jax.design_and_init_carfac(
        params_jax
    )

    # Generate some random inputs.
    # It shouldn't be too long to avoid unit tests running too long.
    # It shouldn't be too short to ensure all AGC layers are run. That is, it
    # should be bigger than 64 (i.e. `prod(AgcDesignParameters.decimation)`).
    n_samp = 200
    n_ears = 1
    random_generator = jax.random.PRNGKey(random_seed)
    run_seg_input = jax.random.normal(random_generator, (n_samp, n_ears))

    # Copy the state first.
    state_jax_copied = copy.deepcopy(state_jax)

    # Only tests the JITted version because this is what we will use.
    naps_jax, _, _, bm_jax, ohc_jax, agc_jax = carfac_jax.run_segment_jit(
        run_seg_input, hypers_jax, weights_jax, state_jax, open_loop=False
    )
    (
        naps_jax_chunked,
        _,
        _,
        bm_chunked,
        ohc_chunked,
        agc_chunked,
    ) = carfac_jax.run_segment_jit_in_chunks_notraceable(
        run_seg_input,
        hypers_jax,
        weights_jax,
        state_jax_copied,
        open_loop=False,
    )
    self.assertLess(jnp.max(abs(naps_jax_chunked - naps_jax)), 1e-7)
    self.assertLess(jnp.max(abs(bm_chunked - bm_jax)), 1e-7)
    self.assertLess(jnp.max(abs(ohc_chunked - ohc_jax)), 1e-7)
    self.assertLess(jnp.max(abs(agc_chunked - agc_jax)), 1e-7)

  @parameterized.product(
      random_seed=[x for x in range(20)],
      ihc_style=['just_hwr', 'one_cap', 'two_cap', 'two_cap_with_syn'],
      n_ears=[1, 2],
      delay_buffer=[False, True],
  )
  def test_equal_forward_pass(
      self, random_seed, ihc_style, n_ears, delay_buffer
  ):
    """Tests whether `run_segment` produces the same results as np version."""
    # Inits JAX version
    params_jax = carfac_jax.CarfacDesignParameters.with_n_ears(n_ears)
    for ear in range(n_ears):
      params_jax.ears[ear].ihc.ihc_style = ihc_style
      params_jax.ears[ear].car.linear_car = False
      params_jax.ears[ear].car.use_delay_buffer = delay_buffer
    hypers_jax, weights_jax, state_jax = carfac_jax.design_and_init_carfac(
        params_jax
    )
    # Inits numpy version
    cfp = carfac_np.design_carfac(
        ihc_style=ihc_style, n_ears=n_ears, use_delay_buffer=delay_buffer
    )

    carfac_np.carfac_init(cfp)
    for i in range(n_ears):
      cfp.ears[i].car_coeffs.linear = False

    # Generate some random inputs.
    # It shouldn't be too long to avoid unit tests running too long.
    # It shouldn't be too short to ensure all AGC layers are run. That is, it
    # should be bigger than 64 (i.e. `prod(AgcDesignParameters.decimation)`).
    n_samp = 200
    random_generator = jax.random.PRNGKey(random_seed)
    run_seg_input = jax.random.normal(random_generator, (n_samp, n_ears))

    # Only tests the JITted version because this is what we will use.
    naps_jax, _, state_jax, bm_jax, seg_ohc_jax, seg_agc_jax = (
        carfac_jax.run_segment_jit(
            run_seg_input, hypers_jax, weights_jax, state_jax, open_loop=False
        )
    )

    naps_np, state_np, bm_np, seg_ohc_np, seg_agc_np = carfac_np.run_segment(
        cfp, run_seg_input, open_loop=False, linear_car=False
    )

    # Tests the generated "naps" are similar.
    self.assertLess(
        jnp.max(abs(naps_jax.block_until_ready() - naps_np)),
        1e-3,  # Low Precision.
    )
    # Tests the generated "bms" are similar.
    self.assertLess(
        jnp.max(abs(bm_jax.block_until_ready() - bm_np)), 1e-3  # Low Precision.
    )
    # Tests the generated "seg_ohcs" are similar.
    self.assertLess(
        jnp.max(abs(seg_ohc_jax.block_until_ready() - seg_ohc_np)),
        2e-3,  # Low Precision
    )
    # Tests the generated "seg_agcs" are similar.
    self.assertLess(
        jnp.max(abs(seg_agc_jax.block_until_ready() - seg_agc_np)),
        self.default_delta,
    )

    # Because different arrays have different `delta`s, we can not easily use
    # `self.container_comparison()`.
    for ear in range(params_jax.n_ears):
      # Compares CAR state.
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.z1_memory,
          state_np.ears[ear].car_state.z1_memory,
          delta=2e-3,  # Low Precision
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.z2_memory,
          state_np.ears[ear].car_state.z2_memory,
          delta=2e-3,  # Low Precision
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.za_memory,
          state_np.ears[ear].car_state.za_memory,
          delta=2e-3,  # Low Precision
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.zb_memory,
          state_np.ears[ear].car_state.zb_memory,
          delta=self.default_delta,
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.dzb_memory,
          state_np.ears[ear].car_state.dzb_memory,
          delta=self.default_delta,
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.zy_memory,
          state_np.ears[ear].car_state.zy_memory,
          delta=1e-4,  # Low Precision
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.g_memory,
          state_np.ears[ear].car_state.g_memory,
          delta=self.default_delta,
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.dg_memory,
          state_np.ears[ear].car_state.dg_memory,
          delta=self.default_delta,
      )
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].car.ac_coupler,
          state_np.ears[ear].car_state.ac_coupler,
          delta=1e-5,  # Low Precision
      )
      # Compares IHC state.
      self.assertSequenceAlmostEqual(
          state_jax.ears[ear].ihc.ihc_accum,
          state_np.ears[ear].ihc_state.ihc_accum,
          delta=8e-3,  # Low Precision
      )
      if cfp.ears[ear].ihc_coeffs.ihc_style != 0:
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].ihc.lpf1_state,
            state_np.ears[ear].ihc_state.lpf1_state,
            delta=1e-3,  # Low Precision
        )
      if cfp.ears[ear].ihc_coeffs.ihc_style == 1:
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].ihc.lpf2_state,
            state_np.ears[ear].ihc_state.lpf2_state,
            delta=5e-4,  # Low Precision
        )
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].ihc.cap_voltage,
            state_np.ears[ear].ihc_state.cap_voltage,
            delta=2e-5,  # Low Precision
        )
      elif cfp.ears[ear].ihc_coeffs.ihc_style == 2:
        # `state_np` won't have `cap1_voltage` or `cap2_voltage` if
        # `one_cap==True`.
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].ihc.cap1_voltage,
            state_np.ears[ear].ihc_state.cap1_voltage,
            delta=1e-5,  # Low Precision
        )
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].ihc.cap2_voltage,
            state_np.ears[ear].ihc_state.cap2_voltage,
            delta=1e-5,  # Low Precision
        )
      elif cfp.ears[ear].ihc_coeffs.ihc_style != 0:
        self.fail('Unsupported IHC style.')
      # Comapares agc state
      for stage in range(hypers_jax.ears[ear].agc[0].n_agc_stages):
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].agc[stage].agc_memory,
            state_np.ears[ear].agc_state[stage].agc_memory,
            delta=1e-5,  # Low Precision
        )
        self.assertSequenceAlmostEqual(
            state_jax.ears[ear].agc[stage].input_accum,
            state_np.ears[ear].agc_state[stage].input_accum,
            delta=3e-5,  # Low precision
        )
        self.assertEqual(
            state_jax.ears[ear].agc[stage].decim_phase,
            state_np.ears[ear].agc_state[stage].decim_phase,
        )

  @parameterized.named_parameters(
      ('default', 0.0, 71),
      ('more_channels', 2.0, 75),
  )
  def test_high_f_factor(self, high_f_factor, expected_n_ch):
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].car.high_f_factor = high_f_factor
    h, _, _ = carfac_jax.design_and_init_carfac(params)
    self.assertEqual(h.ears[0].n_ch, expected_n_ch)


class CarfacStrictPromotionTest(parameterized.TestCase):
  """Tests that CARFAC works under strict dtype promotion."""

  @parameterized.parameters(
      'just_hwr', 'one_cap', 'two_cap', 'two_cap_with_syn'
  )
  @jax.numpy_dtype_promotion('strict')
  def test_design_and_init(self, ihc_style):
    """Design and init should succeed under strict promotion."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = ihc_style
    params.ears[0].car.linear_car = False
    hypers, _, _ = carfac_jax.design_and_init_carfac(params)
    # Verify the model was created with the expected number of channels.
    self.assertGreater(hypers.ears[0].n_ch, 0)

  @parameterized.parameters(
      'just_hwr', 'one_cap', 'two_cap', 'two_cap_with_syn'
  )
  @jax.numpy_dtype_promotion('strict')
  def test_run_segment(self, ihc_style):
    """run_segment should succeed under strict promotion."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = ihc_style
    params.ears[0].car.linear_car = False
    hypers, weights, state = carfac_jax.design_and_init_carfac(params)

    n_samp = 100
    input_waves = jax.random.normal(jax.random.PRNGKey(0), (n_samp, 1))
    naps, _, state, bm, _, _ = carfac_jax.run_segment(
        input_waves, hypers, weights, state, open_loop=False
    )
    # Basic sanity: output shapes should match expectations.
    n_ch = hypers.ears[0].n_ch
    self.assertEqual(naps.shape, (n_samp, n_ch, 1))
    self.assertEqual(bm.shape, (n_samp, n_ch, 1))
    # Verify outputs are finite.
    self.assertTrue(jnp.all(jnp.isfinite(naps)))

  @parameterized.parameters(
      'just_hwr', 'one_cap', 'two_cap', 'two_cap_with_syn'
  )
  @jax.numpy_dtype_promotion('strict')
  def test_run_segment_jit(self, ihc_style):
    """JIT-compiled run_segment should succeed under strict promotion."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = ihc_style
    params.ears[0].car.linear_car = False
    hypers, weights, state = carfac_jax.design_and_init_carfac(params)

    n_samp = 100
    input_waves = jax.random.normal(jax.random.PRNGKey(0), (n_samp, 1))
    jitted_run_segment = jax.jit(
        carfac_jax.run_segment, static_argnames=('hypers', 'open_loop')
    )
    naps, _, state, _, _, _ = jitted_run_segment(
        input_waves, hypers, weights, state, open_loop=False
    )
    n_ch = hypers.ears[0].n_ch
    self.assertEqual(naps.shape, (n_samp, n_ch, 1))
    self.assertTrue(jnp.all(jnp.isfinite(naps)))

  @jax.numpy_dtype_promotion('strict')
  def test_open_loop(self):
    """open_loop=True should work under strict promotion."""
    params = carfac_jax.CarfacDesignParameters()
    hypers, weights, state = carfac_jax.design_and_init_carfac(params)

    n_samp = 100
    input_waves = jax.random.normal(jax.random.PRNGKey(0), (n_samp, 1))
    naps, _, state, _, _, _ = carfac_jax.run_segment(
        input_waves, hypers, weights, state, open_loop=True
    )
    self.assertTrue(jnp.all(jnp.isfinite(naps)))

  @jax.numpy_dtype_promotion('strict')
  def test_two_ears(self):
    """Two-ear model should work under strict promotion."""
    params = carfac_jax.CarfacDesignParameters.with_n_ears(2)
    hypers, weights, state = carfac_jax.design_and_init_carfac(params)

    n_samp = 100
    input_waves = jax.random.normal(jax.random.PRNGKey(0), (n_samp, 2))
    naps, _, state, _, _, _ = carfac_jax.run_segment(
        input_waves, hypers, weights, state, open_loop=False
    )
    n_ch = hypers.ears[0].n_ch
    self.assertEqual(naps.shape, (n_samp, n_ch, 2))
    self.assertTrue(jnp.all(jnp.isfinite(naps)))

  @parameterized.parameters(
      'just_hwr', 'one_cap', 'two_cap', 'two_cap_with_syn'
  )
  @jax.numpy_dtype_promotion('strict')
  def test_init_carfac(self, ihc_style):
    """`design_carfac` then `init_carfac` should match, also under jit."""
    params = carfac_jax.CarfacDesignParameters.with_n_ears(2)
    for ear_params in params.ears:
      ear_params.ihc.ihc_style = ihc_style
    _, expected_weights, expected_state = carfac_jax.design_and_init_carfac(
        params
    )
    hypers, weights = carfac_jax.design_carfac(params)
    chex.assert_trees_all_equal(weights, expected_weights)

    state = carfac_jax.init_carfac(hypers, weights)
    chex.assert_trees_all_equal(state, expected_state)

    # With reduced OHC health (and changed synapse weights when enabled), init
    # should start at the new rest eagerly and under jit, with zero rest ramp.
    for i, health in zip(range(len(weights.ears)), (0.25, 0.75), strict=True):
      ear_weights = weights.ears[i]
      syn_updates = None
      if ear_weights.syn is not None:
        syn = ear_weights.syn
        syn_updates = {
            'n_fibers': syn.n_fibers * jnp.array([0.5, 0.8, 1.0]),
            'v_halfs': (
                syn.v_halfs + jnp.linspace(0.0, 0.05, syn.v_halfs.shape[1])
            ),
        }
      weights = carfac_jax.with_modified_weights(
          weights,
          ear=i,
          car={'ohc_health': health * ear_weights.car.ohc_health},
          syn=syn_updates,
      )
    state = carfac_jax.init_carfac(hypers, weights)
    init_jit = jax.jit(carfac_jax.init_carfac, static_argnames=('hypers',))
    jit_state = init_jit(hypers=hypers, weights=weights)
    chex.assert_trees_all_close(jit_state, state, rtol=1e-6)
    for ear_hypers, ear_weights, ear_state in zip(
        hypers.ears, weights.ears, state.ears, strict=True
    ):
      undamping = ear_weights.car.ohc_health
      chex.assert_trees_all_close(
          ear_state.car.zb_memory, ear_hypers.car.zr_coeffs * undamping
      )
      chex.assert_trees_all_close(
          ear_state.car.g_memory,
          carfac_jax.stage_g(ear_weights.car, undamping),
          rtol=1e-6,
      )
      if ear_weights.syn is not None:
        chex.assert_trees_all_close(
            ear_state.syn.lpf_state, ear_weights.syn.spont_p
        )
        chex.assert_trees_all_close(
            ear_state.syn.reservoirs, ear_weights.syn.res_lpf_inits
        )
    _, _, final_state, _, _, _ = carfac_jax.run_segment(
        jnp.zeros((32, 2)), hypers, weights, state
    )
    for ear_state in final_state.ears:
      chex.assert_trees_all_close(
          ear_state.car.dzb_memory,
          jnp.zeros_like(ear_state.car.dzb_memory),
          atol=1e-6,
      )
      chex.assert_trees_all_close(
          ear_state.car.dg_memory,
          jnp.zeros_like(ear_state.car.dg_memory),
          atol=1e-6,
      )

  @jax.numpy_dtype_promotion('strict')
  def test_syn_rest_follows_weights(self):
    """Fewer fibers and raised v_halfs lower the spont rate only there.

    The rest values match the design when healthy and follow the weights when
    changed, so the synapse holds its rest and the NAP stays at 0 in silence.
    """
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = 'two_cap_with_syn'
    hypers, weights = carfac_jax.design_carfac(params)
    syn = weights.ears[0].syn
    healthy_spont_p = syn.spont_p
    chex.assert_trees_all_close(
        healthy_spont_p,
        jnp.broadcast_to(
            params.ears[0].syn.spont_rates / params.fs, healthy_spont_p.shape
        ),
        rtol=1e-5,
    )

    n_ch = hypers.ears[0].n_ch
    half_ch = n_ch // 2
    v_halfs = jnp.ones((n_ch, 1)) * syn.v_halfs  # Per channel.
    weights = carfac_jax.with_modified_weights(
        weights,
        ear=0,
        syn={
            'n_fibers': syn.n_fibers.at[:half_ch].multiply(0.3),
            'v_halfs': v_halfs.at[:half_ch].add(syn.v_widths[0]),
        },
    )
    spont_p = weights.ears[0].syn.spont_p
    self.assertLess(
        float(jnp.max(spont_p[:half_ch] / healthy_spont_p[:half_ch])), 0.5
    )
    chex.assert_trees_all_close(
        spont_p[half_ch:], healthy_spont_p[half_ch:], rtol=1e-5
    )

    state = carfac_jax.init_carfac(hypers, weights)
    naps, _, end_state, *_ = carfac_jax.run_segment(
        jnp.zeros((2000, 1)), hypers, weights, state
    )
    chex.assert_trees_all_close(naps, jnp.zeros_like(naps), atol=1e-5)
    chex.assert_trees_all_close(
        end_state.ears[0].syn, state.ears[0].syn, atol=1e-6
    )

  @jax.numpy_dtype_promotion('strict')
  def test_syn_rest_grad(self):
    """Gradients reach v_halfs under jit and stay finite past exp overflow."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = 'two_cap_with_syn'
    hypers, weights = carfac_jax.design_carfac(params)
    input_waves = 0.01 * jax.random.normal(jax.random.PRNGKey(0), (100, 1))

    @jax.jit
    def loss(v_halfs):
      w = carfac_jax.with_modified_weights(
          weights, ear=0, syn={'v_halfs': v_halfs}
      )
      state = carfac_jax.init_carfac(hypers, w)
      naps, *_ = carfac_jax.run_segment(input_waves, hypers, w, state)
      return jnp.sum(naps**2)

    syn = weights.ears[0].syn
    grad = jax.grad(loss)(syn.v_halfs)
    self.assertTrue(jnp.all(jnp.isfinite(grad)))
    self.assertGreater(float(jnp.max(jnp.abs(grad))), 0.0)

    # exp(100) overflows float32; jax.nn.sigmoid keeps gradients finite.
    large_grad = jax.grad(loss)(100 * syn.v_widths)
    self.assertTrue(jnp.all(jnp.isfinite(large_grad)))

  @jax.numpy_dtype_promotion('strict')
  def test_with_modified_weights_does_not_mutate(self):
    """`with_modified_weights` returns a copy and leaves the input untouched."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = 'two_cap_with_syn'
    _, weights = carfac_jax.design_carfac(params)
    original = copy.deepcopy(weights)
    new_n_fibers = weights.ears[0].syn.n_fibers * 0.5

    modified = carfac_jax.with_modified_weights(
        weights, car={'ohc_health': 0.5}, syn={'n_fibers': new_n_fibers}
    )

    chex.assert_trees_all_equal(weights, original)
    chex.assert_trees_all_close(
        modified.ears[0].car.ohc_health,
        jnp.full_like(weights.ears[0].car.ohc_health, 0.5),
    )
    chex.assert_trees_all_equal(modified.ears[0].syn.n_fibers, new_n_fibers)

  @jax.numpy_dtype_promotion('strict')
  def test_with_modified_weights_ear(self):
    """Specifying `ear=1` modifies only ear 1 and keeps ear 0 as-is."""
    params = carfac_jax.CarfacDesignParameters.with_n_ears(2)
    _, weights = carfac_jax.design_carfac(params)

    modified = carfac_jax.with_modified_weights(
        weights, ear=1, car={'ohc_health': 0.5}
    )

    self.assertIs(modified.ears[0], weights.ears[0])
    chex.assert_trees_all_close(
        modified.ears[1].car.ohc_health,
        jnp.full_like(weights.ears[1].car.ohc_health, 0.5),
    )

  @jax.numpy_dtype_promotion('strict')
  def test_with_modified_weights_broadcast_and_dtype(self):
    """Scalars broadcast to the old shape and keep float32; 2D shapes stay."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = 'two_cap_with_syn'
    hypers, weights = carfac_jax.design_carfac(params)
    n_ch = hypers.ears[0].n_ch
    per_ch_v_halfs = jnp.ones((n_ch, 1)) * weights.ears[0].syn.v_halfs + 0.01

    modified = carfac_jax.with_modified_weights(
        weights, car={'ohc_health': 0.5}, syn={'v_halfs': per_ch_v_halfs}
    )

    self.assertEqual(modified.ears[0].car.ohc_health.shape, (n_ch,))
    self.assertEqual(modified.ears[0].car.ohc_health.dtype, jnp.float32)
    self.assertEqual(modified.ears[0].syn.v_halfs.shape, (n_ch, 3))
    self.assertEqual(modified.ears[0].syn.v_halfs.dtype, jnp.float32)

  @jax.numpy_dtype_promotion('strict')
  def test_with_modified_weights_errors(self):
    """Invalid field names, properties, stages, shapes, and ears raise."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = 'two_cap_with_syn'
    _, syn_weights = carfac_jax.design_carfac(params)

    with self.assertRaisesRegex(ValueError, r'car\.ohc_helth'):
      carfac_jax.with_modified_weights(syn_weights, car={'ohc_helth': 0.5})
    with self.assertRaisesRegex(ValueError, r'syn\.spont_p.*computed'):
      carfac_jax.with_modified_weights(syn_weights, syn={'spont_p': 0.1})
    with self.assertRaisesRegex(ValueError, r'car\.n_fibers'):
      carfac_jax.with_modified_weights(
          syn_weights, car={'n_fibers': syn_weights.ears[0].syn.n_fibers}
      )
    with self.assertRaisesRegex(ValueError, r'car\.ohc_health.*shape'):
      carfac_jax.with_modified_weights(
          syn_weights, car={'ohc_health': jnp.ones(3)}
      )
    with self.assertRaisesRegex(ValueError, r'ear=1.*out of range'):
      carfac_jax.with_modified_weights(
          syn_weights, ear=1, car={'ohc_health': 0.5}
      )
    with self.assertRaisesRegex(ValueError, r'ear=-1.*out of range'):
      carfac_jax.with_modified_weights(
          syn_weights, ear=-1, car={'ohc_health': 0.5}
      )

    two_cap_params = carfac_jax.CarfacDesignParameters()
    _, two_cap_weights = carfac_jax.design_carfac(two_cap_params)
    with self.assertRaisesRegex(ValueError, r'no synapse'):
      carfac_jax.with_modified_weights(
          two_cap_weights, syn={'n_fibers': syn_weights.ears[0].syn.n_fibers}
      )

  @jax.numpy_dtype_promotion('strict')
  def test_with_modified_weights_init_rest(self):
    """Modified CAR and synapse weights init at the new rest with 0 NAP."""
    params = carfac_jax.CarfacDesignParameters()
    params.ears[0].ihc.ihc_style = 'two_cap_with_syn'
    hypers, weights = carfac_jax.design_carfac(params)
    syn = weights.ears[0].syn
    weights = carfac_jax.with_modified_weights(
        weights,
        ear=0,
        car={'ohc_health': 0.5},
        syn={
            'n_fibers': syn.n_fibers * jnp.array([0.5, 0.8, 1.0]),
            'v_halfs': syn.v_halfs + syn.v_widths,
        },
    )

    state = carfac_jax.init_carfac(hypers, weights)
    chex.assert_trees_all_close(
        state.ears[0].syn.lpf_state, weights.ears[0].syn.spont_p
    )
    chex.assert_trees_all_close(
        state.ears[0].syn.reservoirs, weights.ears[0].syn.res_lpf_inits
    )

    naps, *_ = carfac_jax.run_segment(
        jnp.zeros((2000, 1)), hypers, weights, state
    )
    chex.assert_trees_all_close(naps, jnp.zeros_like(naps), atol=1e-5)


if __name__ == '__main__':
  absltest.main()
