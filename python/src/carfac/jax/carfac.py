"""Implement Dick Lyon's cascade of asymmetric resonators in JAX.

Copyright 2023 The CARFAC Authors. All Rights Reserved.
Author: Richard F. Lyon

This file is part of an implementation of Lyon's cochlear model:
"Cascade of Asymmetric Resonators with Fast-Acting Compression"

Currently this package is not open sourced.
"""

import dataclasses
import functools
import math
import numbers
from typing import (
    Any,
    ClassVar,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
    TypeVar,
)

import jax
import jax.numpy as jnp
import numpy as np

# This file contains all the implementation of CARFAC-JAX and includes the
# following sections.
# 1. Data structure definitions.
#    First, different data structures (`DesignParameters`, `Hypers`, `Weights`
#    and `State`) are defined for each step ("CAR", "AGC", "IHC"), each "ear"
#    and the whole CARFAC. The definitions include part of the default values.
#
#    Explanation and meanings of each type of data classes
#     - `DesignParameters`: used as the input to the design and init functions.
#       They are set manually by users and won't be changed in any functions.
#     - `Hypers`: the hyperparameters. They are produced from the design
#       functions and define the configurations of the model. They are tagged
#       `static` in `jax.jit` so one can use their values in conditionals etc.
#       Model functions or parameter optimization should never change them.
#       These are typically boolean and integer configuration parameters that
#       change the structure of the graph and thus are not differentiable.
#       Notice that, for convenience, we use `Hypers` to contain all the
#       parameters that are produced from design and won't be changed from then
#       on (i.e. in training and model computation). So its parameters may not
#       change the computation graph or even may not be used in any model
#       computation.
#     - `Weights`: the trainable weights. They are created and initialised by
#       the design and init functions. They are part of the inputs of model
#       functions. These values shouldn't be changed in the model functions and
#       should be updated by optimization algorithms.
#     - `State`: the state variables. These are implementation specific and keep
#       the internal state of the model. For the benefit of JAX, which
#       prefers/mandates a purely functional programming style, they are passed
#       as additional function inputs, and their new values are returned as
#       function outputs.
# 2. Design and init functions.
#    Second, design and init functions for each step ("CAR", "AGC", "IHC"), each
#    "ear" and the whole CARFAC are defined. These functions are not JITed so
#    one can use arbitrary python code in it.
#    Normally, users only need to use the `design_and_init_carfac` function to
#    obtained the hyperparameters, trainable weights (initalized) and states
#    (initalized). It calls `design_carfac` and then `init_carfac`, which can
#    also be called separately. All the other design and init functions are
#    called by those two.
# 3. Model functions.
#    Third, the model functions for each step and the `run_segment` function are
#    defined. These functions are meant to be used after being JITted so one
#    must ensure they are JITable. A helper function `run_segment_jit` is also
#    defined to help users run the JITted version of `run_segment` conveniently.
#    But notice that `run_segment_jit` will donate the input state for speed.


###################
# Data Structures #
###################


# Because operations of `jax.numpy.ndarray` like `max/min`, `[]` will generate
# `jax.numpy.ndarray` of size 1 rather than numeric types like `float` or `int`,
# for convenience, we annotate some parameters as a union of numeric type and
# `jax.numpy.ndarray`. For example `float | jnp.ndarray`.
# TODO(honglinyu): should we avoid the unions and only annotate `jnp.ndarray`?
# Specifically, as pointed by @malcolmslaney, will this matter when we run it on
# TPU/GPU?


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarDesignParameters:
  """All the parameters manually set to design the CAR filterbank.

  This object is part of the `CarfacDesignParameter`. It should be assigned by
  the user. It is the input to the design/init functions and shouldn't be used
  in any model functions.
  """

  velocity_scale: float = 0.1  # for the velocity nonlinearity
  v_offset: float = 0.04  # offset gives a quadratic part
  min_zeta: float = 0.10  # minimum damping factor in mid-freq channels
  max_zeta: float = 0.35  # maximum damping factor in mid-freq channels
  first_pole_theta: float = 0.85 * math.pi
  zero_ratio: float = math.sqrt(2)  # how far zero is above pole
  high_f_damping_compression: float = 0.5  # 0 to 1 to compress zeta
  erb_per_step: float = 0.5  # assume G&M's ERB formula
  min_pole_hz: float = 30
  erb_break_freq: float = 165.3  # Greenwood map's break freq.
  erb_q: float = 1000 / (24.7 * 4.37)  # Glasberg and Moore's high-cf ratio
  use_delay_buffer: bool = False
  linear_car: bool = False
  ac_corner_hz: float = 20  # AC couple at 20 Hz corner
  high_f_factor: float = 0.0  # Factor to include more high frequency channels
  # at <100kHz sampling rate (0 gives original CARFAC channel arrangement).


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarHypers:
  """The hyperparameters of CAR (tagged as `static` in `jax.jit`).

  This object will be created and assigned in the design phase. It will be
  passed to the model functions as static arguments (as part of the
  `CarfacHypers`). It often contains booleans or integer configuration
  parameters that would change the structure of the graph, and thus are
  undifferentiable.
  """

  n_ch: int = 0
  use_delay_buffer: bool = False
  linear_car: bool = False

  # After https://github.com/google/carfac/commit/559a2f83, `r1_coeffs`,
  # `a0_coeffs`, `c0_coeffs`, `h_coeffs`, `g0_coeffs` and `zr_coeffs` are not
  # used in model computation so they are moved to `CarHypers`.
  r1_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  a0_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  c0_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  h_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  g0_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  zr_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )

  def _eq_key(self):
    return (
        self.n_ch,
        self.use_delay_buffer,
        self.linear_car,
        id(self.r1_coeffs),
        id(self.a0_coeffs),
        id(self.c0_coeffs),
        id(self.h_coeffs),
        id(self.g0_coeffs),
        id(self.zr_coeffs),
    )

  # Needed by `static_argnums` of `jax.jit`.
  def __hash__(self):
    return hash(self._eq_key())

  def __eq__(self, other):
    if not isinstance(other, CarHypers):
      return False
    return self._eq_key() == other._eq_key()


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarWeights:
  """The trainable weights of the filters.

  As part of the `CarfacWeights`, it will be passed to the model functions but
  shouldn't be modified in the model computations.
  """

  velocity_scale: float = 0.0
  v_offset: float = 0.0

  ohc_health: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  # The parameters for `stage_g`.
  ga_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  gb_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )
  gc_coeffs: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.zeros(())
  )

  ac_coeff: float = 0.0


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarState:
  """All the state variables for the CAR filterbank."""

  z1_memory: jnp.ndarray
  z2_memory: jnp.ndarray
  za_memory: jnp.ndarray
  zb_memory: jnp.ndarray
  dzb_memory: jnp.ndarray
  zy_memory: jnp.ndarray
  g_memory: jnp.ndarray
  dg_memory: jnp.ndarray
  ac_coupler: jnp.ndarray


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class AgcDesignParameters:
  """All the parameters set manually to design the AGC filters."""

  n_stages: int = 4
  time_constants: jnp.ndarray = dataclasses.field(
      default_factory=lambda: 0.002 * 4.0 ** jnp.arange(4, dtype=float)
  )
  agc_stage_gain: float = 2.0  # gain from each stage to next slower stage
  # how often to update the AGC states
  decimation: Tuple[int, ...] = (8, 2, 2, 2)
  agc1_scales: jnp.ndarray = dataclasses.field(
      default_factory=lambda: 1.0
      * math.sqrt(2) ** jnp.arange(4, dtype=float)  # 1 per channel
  )
  agc2_scales: jnp.ndarray = dataclasses.field(
      default_factory=lambda: 1.65 * math.sqrt(2) ** jnp.arange(4, dtype=float)
  )
  agc_mix_coeffs: float = 0.5


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class AgcHypers:
  """The hyperparameters (tagged as `static` in `jax.jit`) of AGC step.

  As part of the `Coefficients`, it is designed/inited based on the `Parameters`
  In the design/init functions. It will be passed to the model functions as
  static arguments.
  Each AGC stage will have 1 `AgcCoefficients`.

  Attributes:
    n_ch: number of channels.
    n_agc_stages: number of AGC stages.
    decimation: the decimation of this AGC stage.
    agc_spatial_iterations: how many times FIR smoothings will be run.
    agc_spatial_n_taps: number of taps of the FIR filter.
    reverse_cumulative_decimation: the cumulative decimation of each stage in
      reverse order.
    max_cumulative_decimation: the maximum cumulative decimation across all AGC
      stages.
  """

  n_ch: int
  n_agc_stages: int
  decimation: int = 0
  agc_spatial_iterations: int = 0
  agc_spatial_n_taps: int = 0
  reverse_cumulative_decimation: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array([64, 32, 16, 8], dtype=int)
  )
  max_cumulative_decimation: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(64, dtype=int)
  )

  def _eq_key(self):
    # Notice that we use the `id` of `jnp.ndarray` rather than its content for
    # speed. This should always be correct because `jnp.ndarray` is immutable.
    # But this also means the equality and hash will be different if this field
    # is assigned to a different array with exactly the same value. We think
    # such case should be very rare in usage.
    return (
        self.n_ch,
        self.n_agc_stages,
        self.decimation,
        self.agc_spatial_iterations,
        self.agc_spatial_n_taps,
        id(self.reverse_cumulative_decimation),
        id(self.max_cumulative_decimation),
    )

  # Needed by `static_argnums` of `jax.jit`.
  def __hash__(self):
    return hash(self._eq_key())

  def __eq__(self, other):
    if not isinstance(other, AgcHypers):
      return False
    return self._eq_key() == other._eq_key()


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class AgcWeights:
  """Trainable weights of the AGC step."""

  agc_epsilon: float = 0.0
  agc_stage_gain: float = 0.0
  agc_spatial_fir: List[float | jnp.ndarray] | None = None
  detect_scale: float = 1.0
  agc_mix_coeffs: float | jnp.ndarray = 0.0
  AGC_polez1: float | jnp.ndarray = 0.0  # pylint: disable=invalid-name
  AGC_polez2: float | jnp.ndarray = 0.0  # pylint: disable=invalid-name


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class AgcState:
  """All the state variables for one stage of the AGC."""

  decim_phase: int
  agc_memory: jnp.ndarray
  input_accum: jnp.ndarray


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class IhcDesignParameters:
  """Variables needed for the inner hair cell implementation."""

  ihc_style: str = 'two_cap'
  tau_lpf: float = 0.000080  # 80 microseconds smoothing twice
  tau_out: float = 0.0005  # depletion tau is pretty fast
  tau_in: float = 0.010  # recovery tau is slower
  tau1_out: float = 0.00050  # depletion tau is pretty fast
  tau1_in: float = 0.00020  # recovery tau is very fast 200 us
  tau2_out: float = 0.001  # depletion tau is pretty fast 1 ms
  tau2_in: float = 0.010  # recovery tau is slower 10ms


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class SynDesignParameters:
  """Variables needed for the synapse implementation.

  `healthy_n_fibers` and `agc_weights` are not automatically adjusted for IHCs
  per channel different from the default. Use `from_ihcs_per_channel` to create
  an instance with the aforementioned parameters adjusted.
  """
  _DEFAULT_IHCS_PER_CHANNEL: ClassVar[int] = 10  # Maybe 20 would be better?
  _DEFAULT_HEALTHY_N_FIBERS: ClassVar[np.ndarray] = np.array(
      [50.0, 35.0, 25.0], dtype=float
  )
  # Tweaked.
  # The weights 1.2 were picked before correctly account for sample rate
  # and number of fibers. This way works for more different numbers.
  _DEFAULT_AGC_WEIGHTS: ClassVar[np.ndarray] = (
      np.array([1.2, 1.2, 1.2], dtype=float) / 22050
  )

  n_classes: int = 3  # Default. Modify params and redesign to change.
  healthy_n_fibers: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(
          # pytype does not recognise that this is lazily evaluated.
          SynDesignParameters._DEFAULT_HEALTHY_N_FIBERS
          * SynDesignParameters._DEFAULT_IHCS_PER_CHANNEL
      )
  )
  spont_rates: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array([50.0, 6.0, 1.0], dtype=float)
  )
  sat_rates: float = 200.0
  sat_reservoir: float = 0.2
  v_width: float = 0.02
  tau_lpf: float = 0.000080
  reservoir_tau: float = 0.02
  agc_weights: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(
          # pytype does not recognise that this is lazily evaluated.
          SynDesignParameters._DEFAULT_AGC_WEIGHTS
          / SynDesignParameters._DEFAULT_IHCS_PER_CHANNEL
      )
  )

  @classmethod
  def from_ihcs_per_channel(
      cls,
      ihcs_per_channel: Optional[int] = None,
      healthy_n_fibers: Optional[jnp.ndarray] = None,
      agc_weights: Optional[jnp.ndarray] = None,
      **kwargs
  ):
    """Creates an instance, adjusting parameters for ihcs_per_channel."""
    ihcs_per_channel = ihcs_per_channel or cls._DEFAULT_IHCS_PER_CHANNEL
    healthy_n_fibers = healthy_n_fibers or jnp.array(
        cls._DEFAULT_HEALTHY_N_FIBERS
    )
    agc_weights = agc_weights or jnp.array(cls._DEFAULT_AGC_WEIGHTS)

    healthy_n_fibers *= ihcs_per_channel
    agc_weights /= ihcs_per_channel

    return cls(
        healthy_n_fibers=healthy_n_fibers, agc_weights=agc_weights, **kwargs
    )


@jax.tree_util.register_dataclass
# A hash is needed if this class is used as a static parameter in a `jax.jit`ted
# function. However, we don't want to mark this class as frozen for convenience.
@dataclasses.dataclass(unsafe_hash=True)
class SynHypers:
  """Hyperparameters for the IHC synapse. Tagged `static` in `jax.jit`."""

  do_syn: bool = False


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class SynWeights:
  """Trainable weights of the IHC synapse."""

  n_fibers: jnp.ndarray
  v_widths: jnp.ndarray
  v_halfs: jnp.ndarray  # Same units as v_recep and v_widths.
  a1: float | jnp.ndarray  # Feedback gain
  a2: float | jnp.ndarray  # Output gain
  agc_weights: jnp.ndarray  # For making a nap out to agc in.
  res_coeff: float | jnp.ndarray
  lpf_coeff: float | jnp.ndarray

  # The rest values are computed from the weights above, so they follow any
  # change to those weights.

  def _rest_r(self) -> jnp.ndarray:
    """Steady-state release rate at v_recep = 0, per channel and class."""
    # `jax.nn.sigmoid` keeps the gradient finite where `exp(v_halfs / v_widths)`
    # would overflow.
    s = jax.nn.sigmoid(-self.v_halfs / self.v_widths)
    return jnp.broadcast_to(s / (1 + self.a1 * s), self.n_fibers.shape)

  @property
  def spont_p(self) -> jnp.ndarray:
    """Resting firing probability per channel and fiber class."""
    return self.a2 * self._rest_r()

  @property
  def res_lpf_inits(self) -> jnp.ndarray:
    """Resting reservoir state per channel and fiber class."""
    return self.a1 * self._rest_r()

  @property
  def spont_sub(self) -> jnp.ndarray:
    """Resting output per channel, subtracted so `syn_out` is 0 at rest."""
    return (self.n_fibers * self.spont_p) @ self.agc_weights


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class SynState:
  """All the state variables for the IHC synapse."""

  reservoirs: jnp.ndarray
  lpf_state: jnp.ndarray


@jax.tree_util.register_dataclass
# A hash is needed if this class is used as a static parameter in a `jax.jit`ted
# function. However, we don't want to mark this class as frozen for convenience.
@dataclasses.dataclass(unsafe_hash=True)
class IhcHypers:
  """Hyperparameters for the inner hair cell. Tagged `static` in `jax.jit`."""

  n_ch: int
  # 0 is just_hwr, 1 is one_cap, 2 is two_cap.
  ihc_style: int


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class IhcWeights:
  """Trainable weights of the IHC step."""

  lpf_coeff: float = 0.0
  out1_rate: float | jnp.ndarray = 0.0
  in1_rate: float = 0.0
  out2_rate: float | jnp.ndarray = 0.0
  in2_rate: float | jnp.ndarray = 0.0
  output_gain: float | jnp.ndarray = 0.0
  rest_output: float | jnp.ndarray = 0.0
  rest_cap2: float | jnp.ndarray = 0.0
  rest_cap1: float | jnp.ndarray = 0.0

  rest_cap: float | jnp.ndarray = 0.0
  out_rate: float | jnp.ndarray = 0.0
  in_rate: float = 0.0


# States can be donated so we must use default_factory to create a freshly new
# one every time.
@jax.tree_util.register_dataclass
@dataclasses.dataclass
class IhcState:
  """All the state variables for the inner-hair cell implementation."""

  ihc_accum: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(0, dtype=float)
  )
  cap_voltage: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(0, dtype=float)
  )
  lpf1_state: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(0, dtype=float)
  )
  lpf2_state: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(0, dtype=float)
  )

  cap1_voltage: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(0, dtype=float)
  )
  cap2_voltage: jnp.ndarray = dataclasses.field(
      default_factory=lambda: jnp.array(0, dtype=float)
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class EarDesignParameters:
  """Parameters manually set to design Carfac for 1 ear."""

  car: CarDesignParameters = dataclasses.field(
      default_factory=CarDesignParameters
  )
  agc: AgcDesignParameters = dataclasses.field(
      default_factory=AgcDesignParameters
  )
  ihc: IhcDesignParameters = dataclasses.field(
      default_factory=IhcDesignParameters
  )
  syn: SynDesignParameters = dataclasses.field(
      default_factory=SynDesignParameters
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class EarHypers:
  """Hyperparameters (tagged as static in `jax.jit`) of 1 ear."""

  n_ch: int
  pole_freqs: jnp.ndarray
  max_channels_per_octave: float
  car: CarHypers
  agc: List[AgcHypers]  # One element per AGC layer.
  ihc: IhcHypers
  syn: SynHypers

  def _eq_key(self):
    # Notice that we use the `id` of `jnp.ndarray` rather than its content for
    # speed. This should always be correct because `jnp.ndarray` is immutable.
    # But this also means the hash/equality will be different if this field is
    # assigned to a different array with exactly the same value. We think such
    # case should be very rare in usage.
    return (
        self.n_ch,
        id(self.pole_freqs),
        self.max_channels_per_octave,
        self.car,
        tuple(self.agc),
        self.ihc,
        self.syn,
    )

  # Needed by `static_argnums` of `jax.jit`.
  def __hash__(self):
    return hash(self._eq_key())

  def __eq__(self, other):
    if not isinstance(other, EarHypers):
      return False
    return self._eq_key() == other._eq_key()


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class EarWeights:
  """Trainable weights of 1 ear."""

  car: CarWeights
  agc: List[AgcWeights]
  ihc: IhcWeights
  syn: SynWeights


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class EarState:
  """The state of 1 ear."""

  car: CarState
  ihc: IhcState
  agc: List[AgcState]
  syn: SynState


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarfacDesignParameters:
  """All the parameters set manually for designing CARFAC."""

  fs: float = 22050.0
  ears: List[EarDesignParameters] = dataclasses.field(
      default_factory=lambda: [EarDesignParameters()]
  )

  @classmethod
  def with_n_ears(cls, n_ears: int, fs: Optional[float] = None):
    """Initialize the Design Parameters dataclass with the number of given ears.

    Args:
      n_ears: Number of ears to design for.
      fs: Samples per second.
    """
    fs = fs or cls.fs
    ears = [EarDesignParameters() for _ in range(n_ears)]
    return cls(fs=fs, ears=ears)

  @property
  def n_ears(self) -> int:
    return len(self.ears)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarfacHypers:
  """All the static variables (tagged as `static` in jax.jit)."""

  ears: List[EarHypers] = dataclasses.field(default_factory=list)

  def _eq_key(self):
    return tuple(self.ears)

  # Needed by `static_argnums` of `jax.jit`.
  def __hash__(self):
    return hash(self._eq_key())

  def __eq__(self, other):
    if not isinstance(other, CarfacHypers):
      return False
    return self._eq_key() == other._eq_key()


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarfacWeights:
  """All the trainable weights."""

  ears: List[EarWeights] = dataclasses.field(default_factory=list)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class CarfacState:
  """All the state variables."""

  ears: List[EarState] = dataclasses.field(default_factory=list)


#############################
# Design and Init Functions #
#############################


# Design/init functions shouldn't be JIT'ed.
# TODO(honglinyu): Now design and init are combined in a single function. This
# is mainly for convenience because `Hypers`, `Weights` and `State` are all set
# up together in the MATLAB and numpy versions. Should we decouple "design" and
# "init" into separate functions?


def hz_to_erb(
    cf_hz: float | jnp.ndarray,
    erb_break_freq: float = 1000 / 4.37,
    erb_q: float = 1000 / (24.7 * 4.37),
):
  """Auditory filter nominal Equivalent Rectangular Bandwidth.

  Ref: Glasberg and Moore: Hearing Research, 47 (1990), 103-138
  ERB = (break_frequency + CF ) / Q, where the break_frequency might default's
  to Greenwood's 165.3, but could be Glasberg Moore's 228.83.




  Args:
    cf_hz: A scalar or a vector of frequencies (CF) to convert to ERB scale
    erb_break_freq: The corner frequency where we go from linear to log
      bandwidth
    erb_q: The width of one filter (Q = cf/Bandwidth)

  Returns:
    A scalar or vector with the ERB scale for the input frequencies.
  """
  return (erb_break_freq + cf_hz) / erb_q


def design_filters(
    ear: int, params: CarfacDesignParameters, pole_freqs: jnp.ndarray
) -> Tuple[CarHypers, CarWeights]:
  """Design the actual CAR filters.

  Args:
    ear: the index of the ear to be designed.
    params: The design parameters.
    pole_freqs: Where to put the poles for each channel.

  Returns:
    The CAR coefficient structure which allows the filters be computed quickly.
  """

  ear_params = params.ears[ear]

  n_ch = len(pole_freqs)

  # Declares return values.
  car_hypers = CarHypers(
      n_ch=n_ch,
      use_delay_buffer=ear_params.car.use_delay_buffer,
      linear_car=ear_params.car.linear_car,
  )
  car_weights = CarWeights()
  car_weights.velocity_scale = ear_params.car.velocity_scale
  car_weights.v_offset = ear_params.car.v_offset
  car_weights.ac_coeff = 2 * jnp.pi * ear_params.car.ac_corner_hz / params.fs

  car_weights.ohc_health = jnp.ones(n_ch)

  # zero_ratio comes in via h.  In book's circuit D, zero_ratio is 1/sqrt(a),
  # and that a is here 1 / (1+f) where h = f*c.
  # solve for f:  1/zero_ratio^2 = 1 / (1+f)
  # zero_ratio^2 = 1+f => f = zero_ratio^2 - 1
  f = ear_params.car.zero_ratio**2 - 1  # nominally 1 for half-octave

  # Make pole positions, s and c coeffs, h and g coeffs, etc.,
  # which mostly depend on the pole angle theta:
  theta = pole_freqs * (2 * math.pi / params.fs)

  c0 = jnp.sin(theta)
  a0 = jnp.cos(theta)

  # different possible interpretations for min-damping r:
  # r = exp(-theta * car_params.min_zeta).
  # Compress theta to give somewhat higher Q at highest thetas:
  ff = ear_params.car.high_f_damping_compression  # 0 to 1; typ. 0.5
  x = theta / math.pi
  zr_coeffs = math.pi * (x - ff * x**3)  # when ff is 0, this is just theta,
  #                       and when ff is 1 it goes to zero at theta = pi.
  max_zeta = ear_params.car.max_zeta
  car_hypers.r1_coeffs = (
      1 - zr_coeffs * max_zeta
  )  # "r1" for the max-damping condition
  min_zeta = ear_params.car.min_zeta
  # Increase the min damping where channels are spaced out more, by pulling
  # 25% of the way toward hz_to_erb/pole_freqs (close to 0.1 at high f)
  min_zetas = min_zeta + 0.25 * (
      hz_to_erb(
          pole_freqs,
          ear_params.car.erb_break_freq,
          ear_params.car.erb_q,
      )
      / pole_freqs
      - min_zeta
  )
  car_hypers.zr_coeffs = zr_coeffs * (max_zeta - min_zetas)
  # how r relates to undamping

  # undamped coupled-form coefficients:
  car_hypers.a0_coeffs = a0
  car_hypers.c0_coeffs = c0

  # the zeros follow via the h_coeffs
  h = c0 * f
  car_hypers.h_coeffs = h

  # Efficient approximation with g as quadratic function of undamping.
  # First get g at both ends and the half-way point. (ref:
  # https://github.com/google/carfac/commit/559a2f83)
  undamping = 0.0
  g0 = design_stage_g(car_hypers, undamping)
  undamping = 1.0
  g1 = design_stage_g(car_hypers, undamping)
  undamping = 0.5
  ghalf = design_stage_g(car_hypers, undamping)
  # Store fixed coefficients for A*undamping.^2 + B^undamping + C
  car_weights.ga_coeffs = 2 * (g0 + g1 - 2 * ghalf)
  car_weights.gb_coeffs = 4 * ghalf - 3 * g0 - g1
  car_weights.gc_coeffs = g0
  # Set up initial stage gains.
  # Maybe re-do this at Init time?
  undamping = car_weights.ohc_health
  # Avoid running this model function at Design time; see tests.
  car_hypers.g0_coeffs = design_stage_g(car_hypers, undamping)  # pyrefly: ignore[bad-argument-type]

  return car_hypers, car_weights


def init_car_state(car_hypers: CarHypers, car_weights: CarWeights) -> CarState:
  """Init the CAR filters' state at the damping set by `ohc_health`.

  Args:
    car_hypers: The CAR hyperparameters, from `design_filters`.
    car_weights: The CAR weights, whose `ohc_health` sets the initial damping.

  Returns:
    The newly initialised CAR state.
  """
  n_ch = car_hypers.n_ch
  undamping = car_weights.ohc_health
  return CarState(
      z1_memory=jnp.zeros((n_ch,)),
      z2_memory=jnp.zeros((n_ch,)),
      za_memory=jnp.zeros((n_ch,)),
      zb_memory=car_hypers.zr_coeffs * undamping,
      dzb_memory=jnp.zeros((n_ch,)),
      zy_memory=jnp.zeros((n_ch,)),
      g_memory=stage_g(car_weights, undamping),
      dg_memory=jnp.zeros((n_ch,)),
      ac_coupler=jnp.zeros((n_ch,)),
  )


def design_stage_g(
    car_hypers: CarHypers, relative_undamping: float
) -> jnp.ndarray:
  """Return the stage gain g needed to get unity gain at DC.

  This function is called only in design functions. So it isn't JITed.
  Args:
    car_hypers: The hyperparameters for the filterbank.
    relative_undamping:  The r variable, defined in section 17.4 of Lyon's book
      to be  (1-b) * NLF(v). The first term is undamping (because b is the
      gain).

  Returns:
    A float vector with the gain for each AGC stage.
  """

  r1 = car_hypers.r1_coeffs  # at max damping
  a0 = car_hypers.a0_coeffs
  c0 = car_hypers.c0_coeffs
  h = car_hypers.h_coeffs
  zr = car_hypers.zr_coeffs
  r = r1 + zr * relative_undamping
  g = (1 - 2 * r * a0 + r**2) / (1 - 2 * r * a0 + h * r * c0 + r**2)

  return g


def ihc_detect(x: float | jnp.ndarray) -> float | jnp.ndarray:
  """An IHC-like sigmoidal detection nonlinearity for the CARFAC.

  Resulting conductance is in about [0...1.3405]
  Args:
    x: the input (BM motion) to the inner hair cell

  Returns:
    The IHC conductance
  """

  if isinstance(x, numbers.Number):
    x_in = jnp.array((float(x),))
  else:
    x_in = x

  # offset of low-end tail into neg x territory
  # this parameter is adjusted for the book, to make the 20% DC
  # response threshold at 0.1
  a = 0.175

  z = jnp.maximum(0.0, x_in + a)
  conductance = z**3 / (z**3 + z**2 + 0.1)

  if isinstance(x, numbers.Number):
    return conductance[0]
  return conductance


def design_ihc_syn(
    ear: int, params: CarfacDesignParameters, n_ch: int
) -> Tuple[SynHypers, Optional[SynWeights]]:
  """Design the IHC Synapse Hypers/Weights.

  Only returns Weights if Params and CarfacHypers are set up to use synapse.

  Args:
    ear: the index of the ear.
    params: all the design parameters
    n_ch: How many channels there are in the filterbank.

  Returns:
    A tuple containing the newly created synapse coefficients and weights.
  """
  ear_params = params.ears[ear]
  ihc_params = ear_params.ihc
  syn_params = ear_params.syn
  if ihc_params.ihc_style != 'two_cap_with_syn':
    hypers = SynHypers(do_syn=False)
    return hypers, None

  hypers = SynHypers(do_syn=True)
  fs = params.fs
  n_classes = syn_params.n_classes
  v_widths = syn_params.v_width * jnp.ones((1, n_classes))
  # Do some design.  First, gains to get sat_rate when sigmoid is 1, which
  # involves the reservoir steady-state solution.
  # Most of these are not per-channel, but could be expanded that way
  # later if desired.
  # Mean sat prob of spike per sample per neuron, likely same for all
  # classes.
  # Use names 1 for sat and 0 for spont in some of these.
  p1 = syn_params.sat_rates / fs
  p0 = syn_params.spont_rates / fs
  w1 = syn_params.sat_reservoir
  q1 = 1 - w1
  # Assume the sigmoid is switching between 0 and 1 at 50% duty cycle, so
  # normalized mean value is 0.5 at saturation.
  s1 = 0.5
  r1 = s1 * w1
  # solve q1 = a1*r1 for gain coeff a1:
  a1 = q1 / r1
  # solve p1 = a2*r1 for gain coeff a2:
  a2 = p1 / r1
  # Now work out how to get the desired spont.
  r0 = p0 / a2
  q0 = r0 * a1
  w0 = 1 - q0
  s0 = r0 / w0
  # Solve for (negative) sigmoid midpoint offset that gets s0 right.
  offsets = jnp.log((1 - s0) / s0)
  agc_weights = fs * syn_params.agc_weights
  n_fibers = jnp.ones((n_ch, 1)) * syn_params.healthy_n_fibers[None, :]
  weights = SynWeights(
      n_fibers=n_fibers,
      v_widths=v_widths,
      v_halfs=offsets[None, :] * v_widths,
      a1=a1,
      a2=a2,
      agc_weights=agc_weights,
      res_coeff=1 - math.exp(-1 / (syn_params.reservoir_tau * fs)),
      lpf_coeff=1 - math.exp(-1 / (syn_params.tau_lpf * fs)),
  )
  return hypers, weights


def init_syn_state(
    n_ch: int, syn_weights: Optional[SynWeights]
) -> Optional[SynState]:
  """Init the IHC synapse state at the rest of its current weights.

  Args:
    n_ch: How many channels there are in the filterbank.
    syn_weights: The synapse weights, or None if there's no synapse.

  Returns:
    The newly initialised synapse state, or None if there's no synapse.
  """
  if syn_weights is None:
    return None
  return SynState(
      reservoirs=jnp.ones((n_ch, 1)) * syn_weights.res_lpf_inits,
      lpf_state=jnp.ones((n_ch, 1)) * syn_weights.spont_p,
  )


def design_ihc(
    ear: int, params: CarfacDesignParameters, n_ch: int
) -> Tuple[IhcHypers, IhcWeights]:
  """Design the inner hair cell implementation from parameters.

  Args:
    ear: the index of the ear.
    params: all the design parameters
    n_ch: How many channels there are in the filterbank.

  Returns:
    A tuple containing the newly created IHC coefficients and weights.
  """
  ear_params = params.ears[ear]

  ihc_params = ear_params.ihc

  if ihc_params.ihc_style == 'just_hwr':
    ihc_style_num = 0
    ihc_weights = IhcWeights()
  elif ihc_params.ihc_style == 'one_cap':
    ihc_style_num = 1
    ro = 1 / ihc_detect(10)  # output resistance at a very high level
    c = ihc_params.tau_out / ro
    ri = ihc_params.tau_in / c
    # to get steady-state average, double ro for 50# duty cycle
    saturation_output = 1 / (2 * ro + ri)
    # also consider the zero-signal equilibrium:
    r0 = 1 / ihc_detect(0)
    current = 1 / (ri + r0)
    cap_voltage = 1 - current * ri
    ihc_weights = IhcWeights()
    ihc_weights.lpf_coeff = 1 - math.exp(-1 / (ihc_params.tau_lpf * params.fs))
    ihc_weights.out_rate = ro / (ihc_params.tau_out * params.fs)
    ihc_weights.in_rate = 1 / (ihc_params.tau_in * params.fs)
    ihc_weights.output_gain = 1 / (saturation_output - current)
    ihc_weights.rest_output = current / (saturation_output - current)
    ihc_weights.rest_cap = cap_voltage
  elif (
      ihc_params.ihc_style == 'two_cap'
      or ihc_params.ihc_style == 'two_cap_with_syn'
  ):
    ihc_style_num = 2
    g1_max = ihc_detect(10)  # receptor conductance at high level

    r1min = 1 / g1_max
    c1 = ihc_params.tau1_out * g1_max  # capacitor for min depletion tau
    r1 = ihc_params.tau1_in / c1  # resistance for recharge tau
    # to get approx steady-state average, double r1min for 50% duty cycle
    # also consider the zero-signal equilibrium:
    g10 = ihc_detect(0)
    r10 = 1 / g10
    rest_current1 = 1 / (r1 + r10)
    cap1_voltage = 1 - rest_current1 * r1  # quiescent/initial state

    # Second cap similar, but using receptor voltage as detected signal.
    max_vrecep = r1 / (r1min + r1)  # Voltage divider from 1.
    # Identity from receptor potential to neurotransmitter conductance:
    g2max = max_vrecep  # receptor resistance at very high level.
    r2min = 1 / g2max
    c2 = ihc_params.tau2_out * g2max
    r2 = ihc_params.tau2_in / c2
    saturation_current2 = 1 / (2 * r2min + r2)
    # Also consider the zero-signal equlibrium
    rest_vrecep = r1 * rest_current1
    g20 = rest_vrecep
    r20 = 1 / g20
    rest_current2 = 1 / (r2 + r20)
    cap2_voltage = 1 - rest_current2 * r2  # quiescent/initial state

    ihc_weights = IhcWeights()
    ihc_weights.lpf_coeff = 1 - math.exp(-1 / (ihc_params.tau_lpf * params.fs))
    ihc_weights.out1_rate = r1min / (ihc_params.tau1_out * params.fs)
    ihc_weights.in1_rate = 1 / (ihc_params.tau1_in * params.fs)
    ihc_weights.out2_rate = r2min / (ihc_params.tau2_out * params.fs)
    ihc_weights.in2_rate = 1 / (ihc_params.tau2_in * params.fs)
    ihc_weights.output_gain = 1 / (saturation_current2 - rest_current2)
    ihc_weights.rest_output = rest_current2 / (
        saturation_current2 - rest_current2
    )
    ihc_weights.rest_cap2 = cap2_voltage
    ihc_weights.rest_cap1 = cap1_voltage
  else:
    raise NotImplementedError
  ihc_hypers = IhcHypers(n_ch=n_ch, ihc_style=ihc_style_num)
  return ihc_hypers, ihc_weights


def init_ihc_state(ihc_hypers: IhcHypers, ihc_weights: IhcWeights) -> IhcState:
  """Init the inner hair cell state at its rest values in `ihc_weights`.

  Args:
    ihc_hypers: The IHC hyperparameters, from `design_ihc`.
    ihc_weights: The IHC weights, from `design_ihc`.

  Returns:
    The newly initialised IHC state.
  """
  n_ch = ihc_hypers.n_ch
  if ihc_hypers.ihc_style == 0:
    return IhcState(ihc_accum=jnp.zeros((n_ch,)))
  elif ihc_hypers.ihc_style == 1:
    return IhcState(
        ihc_accum=jnp.zeros((n_ch,)),
        cap_voltage=ihc_weights.rest_cap * jnp.ones((n_ch,)),
        lpf1_state=ihc_weights.rest_output * jnp.ones((n_ch,)),
        lpf2_state=ihc_weights.rest_output * jnp.ones((n_ch,)),
    )
  elif ihc_hypers.ihc_style == 2:
    return IhcState(
        ihc_accum=jnp.zeros((n_ch,)),
        cap1_voltage=ihc_weights.rest_cap1 * jnp.ones((n_ch,)),
        cap2_voltage=ihc_weights.rest_cap2 * jnp.ones((n_ch,)),
        lpf1_state=ihc_weights.rest_output * jnp.ones((n_ch,)),
        lpf2_state=ihc_weights.rest_output * jnp.ones((n_ch,)),
    )
  else:
    raise NotImplementedError


def design_fir_coeffs(n_taps, delay_variance, mean_delay, n_iter):
  """Design the finite-impulse-response filter needed for AGC smoothing.

  The smoothing function is a space-domain smoothing, but it considered
  here by analogy to time-domain smoothing, which is why its potential
  off-centeredness is called a delay.  Since it's a smoothing filter, it is
  also analogous to a discrete probability distribution (a p.m.f.), with
  mean corresponding to delay and variance corresponding to squared spatial
  spread (in samples, or channels, and the square thereof, respecitively).
  Here we design a filter implementation's coefficient via the method of
  moment matching, so we get the intended delay and spread, and don't worry
  too much about the shape of the distribution, which will be some kind of
  blob not too far from Gaussian if we run several FIR iterations.

  Args:
    n_taps: Width of the spatial filter kernel (either 3 or 5).
    delay_variance: Value, in channels-squared, of how much spread (second
      moment) the filter has about its spatial mean output (delay being a
      time-domain concept apply here to spatial channels domain).
    mean_delay: Value, in channels, of how much of the mean of filter output is
      offset toward basal channels (that is, positive delay means put more
      weight on more apical inputs).
    n_iter: Number of times to apply the 3-point or 5-point FIR filter to
      achieve the desired delay and spread.

  Returns:
    List of 3 FIR coefficients, and a Boolean saying the design was done
    successfully.
  """

  # reduce mean and variance of smoothing distribution by n_iterations:
  mean_delay = mean_delay / n_iter
  delay_variance = delay_variance / n_iter
  if n_taps == 3:
    # based on solving to match mean and variance of [a, 1-a-b, b]:
    a = (delay_variance + mean_delay * mean_delay - mean_delay) / 2
    b = (delay_variance + mean_delay * mean_delay + mean_delay) / 2
    fir = [a, 1 - a - b, b]
    ok = fir[2 - 1] >= 0.25
  elif n_taps == 5:
    # based on solving to match [a/2, a/2, 1-a-b, b/2, b/2]:
    a = (
        (delay_variance + mean_delay * mean_delay) * 2 / 5 - mean_delay * 2 / 3
    ) / 2
    b = (
        (delay_variance + mean_delay * mean_delay) * 2 / 5 + mean_delay * 2 / 3
    ) / 2
    # first and last coeffs are implicitly duplicated to make 5-point FIR:
    fir = [a / 2, 1 - a - b, b / 2]
    ok = fir[2 - 1] >= 0.15
  else:
    raise ValueError('Bad n_taps (%d) in agc_spatial_fir' % n_taps)

  return fir, ok


def design_agc(
    ear: int, params: CarfacDesignParameters, n_ch: int
) -> Tuple[List[AgcHypers], List[AgcWeights]]:
  """Design the AGC implementation from the parameters.

  This has not been updated with MATLAB's `new_way` branch, which enforces a
  1 iteration 3-tap FIR.

  Args:
    ear: the index of the ear.
    params: all the design parameters.
    n_ch: How many channels there are in the filterbank.

  Returns:
    The coefficients for all the stages.
  """
  ear_params = params.ears[ear]

  fs = params.fs

  n_agc_stages = ear_params.agc.n_stages

  # AGC1 pass is smoothing from base toward apex;
  # AGC2 pass is back, which is done first now (in double exp. version)
  agc1_scales = ear_params.agc.agc1_scales
  agc2_scales = ear_params.agc.agc2_scales

  decim = 1

  total_dc_gain = 0

  ##
  # Convert to vector of AGC coeffs
  agc_hypers = []
  agc_weights = []
  for stage in range(n_agc_stages):
    agc_hypers.append(AgcHypers(n_ch=n_ch, n_agc_stages=n_agc_stages))
    agc_weights.append(AgcWeights())

    agc_hypers[stage].decimation = ear_params.agc.decimation[stage]
    tau = ear_params.agc.time_constants[stage]
    # time constant in seconds
    decim = decim * ear_params.agc.decimation[stage]
    # net decim to this stage
    # epsilon is how much new input to take at each update step:
    agc_weights[stage].agc_epsilon = 1 - math.exp(-decim / (tau * fs))

    agc_weights[stage].agc_stage_gain = ear_params.agc.agc_stage_gain

    # effective number of smoothings in a time constant:
    ntimes = tau * (fs / decim)  # typically 5 to 50

    # decide on target spread (variance) and delay (mean) of impulse
    # response as a distribution to be convolved ntimes:
    # TODO(dicklyon): specify spread and delay instead of scales?
    delay = (agc2_scales[stage] - agc1_scales[stage]) / ntimes
    spread_sq = (agc1_scales[stage] ** 2 + agc2_scales[stage] ** 2) / ntimes

    # get pole positions to better match intended spread and delay of
    # [[geometric distribution]] in each direction (see wikipedia)
    u = 1 + 1 / spread_sq  # these are based on off-line algebra hacking.
    p = u - math.sqrt(u**2 - 1)  # pole that would give spread if used twice.
    dp = delay * (1 - 2 * p + p**2) / 2
    polez1 = p - dp
    polez2 = p + dp
    agc_weights[stage].AGC_polez1 = polez1
    agc_weights[stage].AGC_polez2 = polez2

    # try a 3- or 5-tap FIR as an alternative to the double exponential:
    n_taps = 0
    done = False
    n_iterations = 1
    agc_spatial_fir = None
    while not done:
      if n_taps == 0:
        # first attempt a 3-point FIR to apply once:
        n_taps = 3
      elif n_taps == 3:
        # second time through, go wider but stick to 1 iteration
        n_taps = 5
      elif n_taps == 5:
        # apply FIR multiple times instead of going wider:
        n_iterations = n_iterations + 1
        if n_iterations > 16:
          raise ValueError('Too many n_iterations in CARFAC AGC design')
      else:
        # to do other n_taps would need changes in spatial_smooth
        # and in Design_fir_coeffs
        raise ValueError('Bad n_taps (%d) in design_agc' % n_taps)

      [agc_spatial_fir, done] = design_fir_coeffs(
          n_taps, spread_sq, delay, n_iterations
      )

    # When done, store the resulting FIR design in coeffs:
    agc_hypers[stage].agc_spatial_iterations = n_iterations
    agc_weights[stage].agc_spatial_fir = agc_spatial_fir
    agc_hypers[stage].agc_spatial_n_taps = n_taps

    agc_hypers[stage].reverse_cumulative_decimation = jnp.flip(
        jnp.cumprod(jnp.asarray(ear_params.agc.decimation))
    )
    agc_hypers[stage].max_cumulative_decimation = max(
        agc_hypers[stage].reverse_cumulative_decimation
    )

    # accumulate DC gains from all the stages, accounting for stage_gain:
    total_dc_gain = total_dc_gain + ear_params.agc.agc_stage_gain ** (stage)

    # TODO(dicklyon) -- is this the best binaural mixing plan?
    if stage == 0:
      agc_weights[stage].agc_mix_coeffs = 0.0
    else:
      agc_weights[stage].agc_mix_coeffs = ear_params.agc.agc_mix_coeffs / (
          tau * (fs / decim)
      )

  # adjust stage 1 detect_scale to be the reciprocal DC gain of the AGC filters:
  agc_weights[0].detect_scale = 1 / total_dc_gain

  return agc_hypers, agc_weights


def init_agc_state(agc_hypers: List[AgcHypers]) -> List[AgcState]:
  """Init the AGC state for all the stages.

  Args:
    agc_hypers: The AGC hyperparameters for all the stages, from `design_agc`.

  Returns:
    The newly initialised AGC state for all the stages.
  """
  return [
      AgcState(
          decim_phase=0,
          agc_memory=jnp.zeros((stage_hypers.n_ch,)),
          input_accum=jnp.zeros((stage_hypers.n_ch,)),
      )
      for stage_hypers in agc_hypers
  ]


def design_carfac(
    params: CarfacDesignParameters,
) -> Tuple[CarfacHypers, CarfacWeights]:
  """Design the CARFAC model.

  To make a state to run it with, call `init_carfac`.

  Args:
    params: all the design params. Won't be changed in this function.

  Returns:
    Newly created hypers and trainable weights of CARFAC model.
  """
  hypers = CarfacHypers()
  weights = CarfacWeights()

  for ear, ear_params in enumerate(params.ears):
    # first figure out how many filter stages (PZFC/CARFAC channels):
    pole_hz = ear_params.car.first_pole_theta * params.fs / (2 * math.pi)
    n_ch = 0
    while pole_hz > ear_params.car.min_pole_hz:
      n_ch = n_ch + 1
      # Factor that increases channel density at high frequencies.
      high_f_chan = (
          1.0 - ear_params.car.high_f_factor * (pole_hz / params.fs) ** 2
      )
      pole_hz = pole_hz - high_f_chan * ear_params.car.erb_per_step * hz_to_erb(
          pole_hz, ear_params.car.erb_break_freq, ear_params.car.erb_q
      )

    # Now we have n_ch, the number of channels, so can make the array
    # and compute all the frequencies again to put into it:
    pole_freqs = jnp.zeros((n_ch,))  # float64 didn't help
    pole_hz = ear_params.car.first_pole_theta * params.fs / (2 * math.pi)
    for ch in range(n_ch):
      if jnp.__name__ == 'jax.numpy':  # for debugging.
        pole_freqs = pole_freqs.at[ch].set(pole_hz)
      else:
        pole_freqs[ch] = pole_hz
      # Factor that increases channel density at high frequencies.
      high_f_chan = (
          1.0 - ear_params.car.high_f_factor * (pole_hz / params.fs) ** 2
      )
      pole_hz = pole_hz - high_f_chan * ear_params.car.erb_per_step * hz_to_erb(
          pole_hz, ear_params.car.erb_break_freq, ear_params.car.erb_q
      )
    # Now we have n_ch, the number of channels, and pole_freqs array.
    max_channels_per_octave = 1 / math.log(pole_freqs[0] / pole_freqs[1], 2)

    # Convert to include an ear_array, each w coeffs...
    car_hypers, car_weights = design_filters(ear, params, pole_freqs)
    agc_hypers, agc_weights = design_agc(ear, params, n_ch)
    ihc_hypers, ihc_weights = design_ihc(ear, params, n_ch)
    syn_hypers, syn_weights = design_ihc_syn(ear, params, n_ch)

    ear_hypers = EarHypers(
        n_ch=n_ch,
        pole_freqs=pole_freqs,
        max_channels_per_octave=max_channels_per_octave,
        car=car_hypers,
        agc=agc_hypers,
        ihc=ihc_hypers,
        syn=syn_hypers,
    )
    hypers.ears.append(ear_hypers)

    ear_weights = EarWeights(
        car=car_weights,
        agc=agc_weights,
        ihc=ihc_weights,
        syn=syn_weights,  # pyrefly: ignore[bad-argument-type]
    )
    weights.ears.append(ear_weights)

  return hypers, weights


def init_carfac(hypers: CarfacHypers, weights: CarfacWeights) -> CarfacState:
  """Init the CARFAC model's state for its current weights.

  Pure, so it can be JITed with `hypers` static.

  Args:
    hypers: The hypers, from `design_carfac`.
    weights: The weights, from `design_carfac` and possibly changed since.

  Returns:
    The newly initialised state of CARFAC model.
  """
  return CarfacState(
      ears=[
          EarState(
              car=init_car_state(ear_hypers.car, ear_weights.car),
              agc=init_agc_state(ear_hypers.agc),
              ihc=init_ihc_state(ear_hypers.ihc, ear_weights.ihc),
              syn=init_syn_state(  # pyrefly: ignore[bad-argument-type]
                  ear_hypers.n_ch, ear_weights.syn
              ),
          )
          for ear_hypers, ear_weights in zip(
              hypers.ears, weights.ears, strict=True
          )
      ]
  )


_T = TypeVar('_T')


def _like(old: Any, new: Any, *, stage: str, field: str) -> jax.Array:
  """Validates shape and casts `new` to `old`'s dtype (and shape if scalar)."""
  old_shape = jnp.shape(old)
  new_shape = jnp.shape(new)
  try:
    jnp.broadcast_shapes(new_shape, old_shape)
  except ValueError as err:
    raise ValueError(
        f'{stage}.{field}: shape {new_shape} does not broadcast with'
        f' {old_shape}.'
    ) from err
  old_arr = jnp.asarray(old)
  value = jnp.asarray(new, dtype=old_arr.dtype)
  if value.ndim == 0 and old_arr.ndim > 0:
    value = jnp.broadcast_to(value, old_arr.shape)
  return value


def _replace_stage_weights(
    stage_weights: _T, updates: Mapping[str, Any], stage: str
) -> _T:
  """Returns a copy of a stage weights dataclass with validated `updates`."""
  valid_fields = {f.name for f in dataclasses.fields(stage_weights)}
  converted = {}
  for name, value in updates.items():
    if name not in valid_fields:
      valid = ', '.join(sorted(valid_fields))
      if isinstance(getattr(type(stage_weights), name, None), property):
        raise ValueError(
            f'{stage}.{name} is computed from the weights and cannot be set;'
            f' valid fields are: {valid}.'
        )
      raise ValueError(
          f'Unknown field {stage}.{name}; valid fields are: {valid}.'
      )
    old = getattr(stage_weights, name)
    converted[name] = _like(old, value, stage=stage, field=name)
  return dataclasses.replace(stage_weights, **converted)


def with_modified_weights(
    weights: CarfacWeights,
    *,
    ear: Optional[int] = None,
    car: Optional[Mapping[str, Any]] = None,
    syn: Optional[Mapping[str, Any]] = None,
) -> CarfacWeights:
  """Returns a copy of `weights` with the given CAR or synapse fields replaced.

  Intended to be called between `design_carfac` and `init_carfac` so that
  `init_carfac` computes the rest state for the new weights without mutating
  the original `CarfacWeights`. All values are absolute replacements (not
  multipliers). Replacement values are cast to the existing field's dtype;
  scalars broadcast to the existing shape, while non-scalar arrays keep their
  given shape as long as it broadcasts with the existing shape (e.g. replacing
  `(1, n_classes)` `v_halfs` with `(n_ch, n_classes)`). Pure and traceable, so
  safe inside `jax.jit` and `jax.grad`.

  `ihc` and `agc` weights are not yet supported: IHC rest values
  (`rest_output`, `rest_cap*`) are still stored rather than computed from the
  weights, and `agc` is a list of per-stage weights.

  Example::

    hypers, weights = carfac_jax.design_carfac(params)
    weights = carfac_jax.with_modified_weights(
        weights, ear=0, car={'ohc_health': 0.5}
    )
    state = carfac_jax.init_carfac(hypers, weights)

  Args:
    weights: The `CarfacWeights` to copy and update. Left unchanged.
    ear: Index of the ear to modify, or `None` to modify every ear.
    car: Optional mapping of `CarWeights` field name to replacement value.
    syn: Optional mapping of `SynWeights` field name to replacement value.

  Returns:
    A new `CarfacWeights` with the requested replacements applied.

  Raises:
    ValueError: If `ear` is out of range, `syn` is given for an ear without a
      synapse, a field name is unknown (or is a computed property), or a new
      value's shape does not broadcast with the existing field's shape.
  """
  n_ears = len(weights.ears)
  if ear is not None and not 0 <= ear < n_ears:
    raise ValueError(f'ear={ear} is out of range for {n_ears} ear(s).')

  new_ears = []
  for i, ear_weights in enumerate(weights.ears):
    if ear is not None and i != ear:
      new_ears.append(ear_weights)
      continue
    new_car = (
        _replace_stage_weights(ear_weights.car, car, 'car')
        if car
        else ear_weights.car
    )
    if syn:
      if ear_weights.syn is None:
        raise ValueError(
            f'Cannot modify syn weights for ear {i}: ear has no synapse'
            " (ihc_style is not 'two_cap_with_syn')."
        )
      new_syn = _replace_stage_weights(ear_weights.syn, syn, 'syn')
    else:
      new_syn = ear_weights.syn
    new_ears.append(dataclasses.replace(ear_weights, car=new_car, syn=new_syn))
  return dataclasses.replace(weights, ears=new_ears)


def design_and_init_carfac(
    params: CarfacDesignParameters,
) -> Tuple[CarfacHypers, CarfacWeights, CarfacState]:
  """Design and init the CARAFAC model.

  The same as `design_carfac` followed by `init_carfac`.

  Args:
    params: all the design params. Won't be changed in this function.

  Returns:
    Newly created and initialised hypers, trainable weights and state of
    CARFAC model.
  """
  hypers, weights = design_carfac(params)
  state = init_carfac(hypers, weights)
  return hypers, weights, state


####################
# Model Functions  #
####################


def stage_g(
    car_weights: CarWeights, undamping: float | jnp.ndarray
) -> jnp.ndarray:
  """Return the stage gain g needed to get unity gain at DC, using a quadratic approximation.

  Args:
    car_weights: The trainable weights for the filterbank.
    undamping:  The r variable, defined in section 17.4 of Lyon's book to be
      (1-b) * NLF(v). The first term is undamping (because b is the gain).

  Returns:
    A float vector with the gain for each AGC stage.
  """
  return (
      car_weights.ga_coeffs * (undamping**2)
      + car_weights.gb_coeffs * undamping
      + car_weights.gc_coeffs
  )


def ohc_nlf(velocities: jnp.ndarray, car_weights: CarWeights) -> jnp.ndarray:
  """The outer hair cell non-linearity.

  Start with a quadratic nonlinear function, and limit it via a
  rational function; make the result go to zero at high
  absolute velocities, so it will do nothing there. See section 17.2 of Lyon's
  book.

  Args:
    velocities: the BM velocities
    car_weights: CarWeights that contains the data needed for computation.

  Returns:
    A nonlinear nonnegative function of velocities.
  """

  nlf = 1.0 / (
      1 + (velocities * car_weights.velocity_scale + car_weights.v_offset) ** 2
  )

  return nlf


def ear_ch_scan(
    in_out: jax.Array, g_zy: Tuple[jax.Array, jax.Array]
) -> Tuple[jax.Array, jax.Array]:
  """Propagates the BM action down the cochlea, to new channels.

  This function is the guts of a jax.lax.scan call.

  Args:
    in_out: the output from the previous channel.
    g_zy: the g and zy values for the current channel.

  Returns:
    the output for the current channel (as a carry), and the output for the
    current channel (as an output for the scan).
  """
  g, zy = g_zy
  new_in_out = g * (in_out + zy)
  return new_in_out, new_in_out


def car_step(
    x_in: jax.Array,
    car_hypers: CarHypers,
    car_weights: CarWeights,
    car_state: CarState,
):
  """The step function of the cascaded filters."""
  g = car_state.g_memory + car_state.dg_memory  # interp g
  zb = car_state.zb_memory + car_state.dzb_memory  # AGC interpolation car_state
  # update the nonlinear function of "velocity", and za (delay of z2):
  za = car_state.za_memory
  v = car_state.z2_memory - za
  if car_hypers.linear_car:
    nlf = 1  # To allow testing
  else:
    nlf = ohc_nlf(v, car_weights)
  r = car_hypers.r1_coeffs + zb * nlf  #  zb * nfl is "undamping" delta r.
  za = car_state.z2_memory

  #  now reduce car_state by r and rotate with the fixed cos/sin coeffs:
  z1 = r * (
      car_hypers.a0_coeffs * car_state.z1_memory
      - car_hypers.c0_coeffs * car_state.z2_memory
  )
  #  z1 = z1 + inputs
  z2 = r * (
      car_hypers.c0_coeffs * car_state.z1_memory
      + car_hypers.a0_coeffs * car_state.z2_memory
  )

  if car_hypers.use_delay_buffer:
    # Optional fully-parallel update uses a delay per stage.
    zy = car_state.zy_memory
    # Propagate delayed last outputs zy and fill in new input.
    zy = jnp.insert(zy[0:-1], 0, x_in)
    z1 = z1 + zy  # add new stage inputs to z1 states
    zy = g * (car_hypers.h_coeffs * z2 + zy)  # Outputs from z2
  else:
    # Ripple input-output path to avoid delay...
    # this is the only part that doesn't get computed "in parallel":
    zy = car_hypers.h_coeffs * z2  # partial output
    _, zy = jax.lax.scan(ear_ch_scan, x_in, (g, zy))
    z1 += jnp.hstack((x_in, zy[:-1]))

  #  put new car_state back in place of old
  #  (z1 is a genuine temp; the others can update by reference in C)
  car_state.z1_memory = z1
  car_state.z2_memory = z2
  car_state.za_memory = za
  car_state.zb_memory = zb
  car_state.zy_memory = zy
  car_state.g_memory = g

  ac_diff = zy - car_state.ac_coupler
  car_state.ac_coupler = car_state.ac_coupler + car_weights.ac_coeff * ac_diff

  return ac_diff, car_state


def syn_step(
    v_recep: jnp.ndarray,
    syn_weights: SynWeights,
    syn_state: SynState,
) -> Tuple[jnp.ndarray, jnp.ndarray, SynState]:
  """Step the inner-hair cell model with ont input sample."""
  # Drive multiple synapse classes with receptor potential from IHC,
  # returning instantaneous spike rates per class, for a group of neurons
  # associated with the CF channel, including reductions due to synaptopathy.
  # Normalized offset position into neurotransmitter release sigmoid.
  x = (v_recep[None, :] - jnp.transpose(syn_weights.v_halfs)) / jnp.transpose(
      syn_weights.v_widths
  )
  x = jnp.transpose(x)
  s = jax.nn.sigmoid(x)  # Between 0 and 1; positive at rest.
  q = syn_state.reservoirs  # aka 1 - w, between 0 and 1; positive at rest.
  r = (1 - q) * s  # aka w*s, between 0 and 1, proportional to release rate.

  # Smooth once with LPF (receptor potential was already smooth), after
  # applying the gain coeff a2 to convert to firing prob per sample.
  syn_state.lpf_state = syn_state.lpf_state + syn_weights.lpf_coeff * (
      syn_weights.a2 * r - syn_state.lpf_state
  )  # this is firing probs.
  firing_probs = syn_state.lpf_state  # Poisson rate per neuron per sample.
  # Include number of effective neurons per channel here, and interval T;
  # so the rates (instantaneous action potentials per second) can be huge.
  firings = syn_weights.n_fibers * firing_probs

  # Feedback, to update reservoir state q for next time.
  syn_state.reservoirs = q + syn_weights.res_coeff * (syn_weights.a1 * r - q)
  # Make an output that resembles ihc_out, to go to agc_in
  # (collapse over classes).
  # Includes synaptopathy's presumed effect of reducing feedback via n_fibers.
  # spont_sub is the resting drive for the current weights at v_recep = 0,
  # subtracted so that syn_out is 0 in quiet.
  # The weight multiplication is an inner product, reducing n_classes
  # columns to 1 column (first transpose the agc_weights row to a column).
  syn_out = (
      syn_weights.n_fibers * firing_probs
  ) @ syn_weights.agc_weights - syn_weights.spont_sub

  return syn_out, firings, syn_state


def ihc_step(
    bm_out: jnp.ndarray,
    ihc_hypers: IhcHypers,
    ihc_weights: IhcWeights,
    ihc_state: IhcState,
) -> Tuple[jnp.ndarray, jnp.ndarray, IhcState]:
  """Step the inner-hair cell model with ont input sample.

  One sample-time update of inner-hair-cell (IHC) model, including the
  detection nonlinearity and one or two capacitor state variables.

  Args:
    bm_out: The output from the CAR filterbank
    ihc_hypers: all the static coefficients.
    ihc_weights: all the trainable weights.
    ihc_state: The ihc state.

  Returns:
    The firing probability of the hair cells in each channel,
    the receptor potential output and the new state.
  """

  v_recep = jnp.zeros(ihc_hypers.n_ch)
  if ihc_hypers.ihc_style == 0:
    ihc_out = jnp.minimum(2, jnp.maximum(0, bm_out))
    #  limit it for stability
  else:
    conductance = ihc_detect(bm_out)  # rectifying nonlinearity

    if ihc_hypers.ihc_style == 1:
      ihc_out = conductance * ihc_state.cap_voltage
      ihc_state.cap_voltage = (
          ihc_state.cap_voltage
          - ihc_out * ihc_weights.out_rate
          + (1 - ihc_state.cap_voltage) * ihc_weights.in_rate
      )
      #  smooth it twice with LPF:
      ihc_out = ihc_out * ihc_weights.output_gain
      ihc_state.lpf1_state = ihc_state.lpf1_state + ihc_weights.lpf_coeff * (
          ihc_out - ihc_state.lpf1_state
      )
      ihc_state.lpf2_state = ihc_state.lpf2_state + ihc_weights.lpf_coeff * (
          ihc_state.lpf1_state - ihc_state.lpf2_state
      )
      ihc_out = ihc_state.lpf2_state - ihc_weights.rest_output
    else:
      # Change to 2-cap version mediated by receptor potential at cap1:
      # Geisler book fig 8.4 suggests 40 to 800 Hz corner.
      receptor_current = conductance * ihc_state.cap1_voltage
      # "out" means charge depletion; "in" means restoration toward 1.
      ihc_state.cap1_voltage = (
          ihc_state.cap1_voltage
          - receptor_current * ihc_weights.out1_rate
          + (1 - ihc_state.cap1_voltage) * ihc_weights.in1_rate
      )
      receptor_potential = 1 - ihc_state.cap1_voltage
      ihc_out = receptor_potential * ihc_state.cap2_voltage
      ihc_state.cap2_voltage = (
          ihc_state.cap2_voltage
          - ihc_out * ihc_weights.out2_rate
          + (1 - ihc_state.cap2_voltage) * ihc_weights.in2_rate
      )
      ihc_out = ihc_out * ihc_weights.output_gain
      ihc_state.lpf1_state = ihc_state.lpf1_state + ihc_weights.lpf_coeff * (
          ihc_out - ihc_state.lpf1_state
      )
      ihc_out = ihc_state.lpf1_state - ihc_weights.rest_output
      v_recep = ihc_weights.rest_cap1 - ihc_state.cap1_voltage

  # for where decimated output is useful
  ihc_state.ihc_accum = ihc_state.ihc_accum + ihc_out

  return ihc_out, v_recep, ihc_state


def _agc_step_jit_helper(
    depth: int,
    n_agc_stages: int,
    agc_hypers: List[AgcHypers],
    agc_weights: List[AgcWeights],
    agc_in: jax.Array,
    state: List[AgcState],
) -> List[AgcState]:
  """Compute agc step using a loop.

  Args:
    depth: how many smoothing stages do we need to compute.
    n_agc_stages: total number of stages. It equals to coeffs[0].n_agc_stages.
      We make it a standalone arg to make it static.
    agc_hypers: the details of the AGC design.
    agc_weights: all the trainable weights.
    agc_in: the input data for this stage, a vector of channel values
    state: the state of each channel's AGC.

  Returns:
    A list of updated AgcState objects.
  """
  # [1st loop]: update `input_accum`. This needs to be from stage 1 to stage 4.

  # Stage 0 always accumulates input. And its `agc_in` is the input argument.
  state[0].input_accum = state[0].input_accum + agc_in
  # For the other stages, its `agc_in` comes from the average of previous stage.
  # Here "a smooth stage will be computed" means two things,
  #   1) Its OWN `input_accum` will be accumulated because it will sample a new
  #      data point from the previous stage.
  #   2) Its NEXT stage's `input_accum` will be accumulated because the next
  #      smooth stage will sample a new data point too.
  for stage in range(depth):
    # Checking `stage < n_agc_stages - 1` is needed because,
    #   1) `depth` can equal `n_agc_stages` which is out-of-bounds.
    #   2) No matter `depth=n_agc_stages-1` or `depth=n_agc_stages`, we both and
    #      only need to update the `state[n_agc_stages-1].input_accum` which is
    #     of the last stage. And `state[0].input_accum` has been updated above.
    if stage < n_agc_stages - 1:
      state[stage + 1].input_accum = (
          state[stage + 1].input_accum
          + state[stage].input_accum / agc_hypers[stage].decimation
      )

  # [2nd loop]: compute `agc_memory`. This needs to be from stage 4 to stage 1.
  for stage in reversed(range(depth)):
    agc_in = state[stage].input_accum / agc_hypers[stage].decimation
    state[stage].input_accum = jnp.zeros_like(
        state[stage].input_accum
    )  # reset accumulator
    if stage < n_agc_stages - 1:
      agc_in = (
          agc_in
          + agc_weights[stage].agc_stage_gain * state[stage + 1].agc_memory
      )

    agc_stage_state = state[stage].agc_memory
    # first-order recursive smoothing filter update, in time:
    agc_stage_state = agc_stage_state + agc_weights[stage].agc_epsilon * (
        agc_in - agc_stage_state
    )
    # spatial smooth:
    agc_stage_state = spatial_smooth_jit(
        agc_hypers[stage], agc_weights[stage], agc_stage_state
    )
    # and store the state back (in C++, do it all in place?)
    state[stage].agc_memory = agc_stage_state

  return state


def agc_step(
    detects: jax.Array,
    agc_hypers: List[AgcHypers],
    agc_weights: List[AgcWeights],
    state: List[AgcState],
) -> Tuple[bool, List[AgcState]]:
  """One time step of the AGC state update; decimates internally.

  Args:
    detects: The output of the IHC stage, input to AGC.
    agc_hypers: all the coefficients.
    agc_weights: all the trainable weights.
    state: A list of AGC states.

  Returns:
    A bool to indicate whether the AGC output has updated, and the new state.
  """
  # Figures out how many smoothing stages we need to run without using
  # conditionals. The basic idea is to avoid using loop "break".
  # # Version 1: Use "python loop + arithmetics".
  # depth = 0  # how many stages of smoothings should we run.
  # if_inc = 1  # denotes whether to increase the depth.
  # for stage in range(n_agc_stages):
  #   new_decim_phase = jnp.mod(
  #       state[stage].decim_phase + 1, coeffs[stage].decimation
  #   )
  #   # This is equivalent to
  #   # `decim_phase = if_inc == 0 ? decim_phase : new_decim_phase`.
  #   # When `if_inc` becomes 0, it means the current stage can't receive a
  #   # sample this time.
  #   state[stage].decim_phase = (
  #       state[stage].decim_phase
  #       + (new_decim_phase - state[stage].decim_phase) * if_inc
  #   )
  #   # This is equivalent to `if_inc = if_inc and (new_decim_phase == 0)`.
  #   # We should only increase `depth` when the current layer receives sample.
  #   # (i.e. `new_decim_phase == 0`). And whenever `if_inc = 0`, it should be 0
  #   # for in the following.
  #   if_inc = if_inc * (new_decim_phase == 0)
  #   # `if_inc` can only be 0 or 1.
  #   depth = depth + if_inc

  # Version 2: Use "python loop + jnp logicals"
  depth = 0
  if_inc = True
  n_agc_stages = agc_hypers[0].n_agc_stages
  for stage in range(n_agc_stages):
    state[stage].decim_phase = jax.lax.cond(
        if_inc,
        lambda x, y: jnp.mod(x + 1, y),
        lambda x, y: x,
        state[stage].decim_phase,
        agc_hypers[stage].decimation,
    )
    if_inc = jnp.logical_and(if_inc, state[stage].decim_phase == 0)
    depth = jax.lax.cond(if_inc, lambda: depth + 1, lambda: depth)

  # TODO(honglinyu): Version 3: "jnp.argmax"
  # Currently, we store each stage's own decimation and sample index separately.
  # We can change that to, e.g.,
  #   1. Store a single sample index like sample_index.
  #   2. Store the overall decimation of each stage. For example, currently, the
  #      default "per-stage decimation" is [8, 2, 2, 2]. We can store something
  #      like `overall_decimation = [8, 16, 32, 64]` or its reverse-order
  #      version `rev_overall_decimation = [64, 32, 16, 8]`. Then we can get the
  #      `depth` by something like,
  #   `n_agc_stages - jnp.argmin(jnp.mod(rev_overall_decimation, sample_index))`
  # Notice that using "jnp.lax.while_loop" to "early stopping" shouldn't be
  # possible.

  updated = depth != 0

  agc_in = agc_weights[0].detect_scale * detects

  branch_fns = [
      functools.partial(_agc_step_jit_helper, i, n_agc_stages, agc_hypers)
      for i in range(n_agc_stages + 1)
  ]
  state = jax.lax.switch(depth, branch_fns, agc_weights, agc_in, state)

  return updated, state


def _shift_right_one(s: jax.Array) -> jax.Array:
  """Shifts a vector to the right by one.

  The blank element at the start of the vector is filled in with a copy of the
  first element. For example, [1, 2, 3, 4, 5] becomes [1, 1, 2, 3, 4].

  Args:
    s: The vector to shift.

  Returns:
    The shifted vector.
  """
  return jnp.concat((s[0, jnp.newaxis, ...], s[:-1, ...]))


def _shift_left_one(s: jax.Array) -> jax.Array:
  """Shifts a vector to the left by one.

  The blank element at the end of the vector is filled in with a copy of the
  last element. For example, [1, 2, 3, 4, 5] becomes [2, 3, 4, 5, 5].

  Args:
    s: The vector to shift.

  Returns:
    The shifted vector.
  """
  return jnp.concat((s[1:, ...], s[-1, jnp.newaxis, ...]))


def spatial_smooth_jit(
    agc_hypers: AgcHypers, weights: AgcWeights, stage_state: jax.Array
) -> jax.Array:
  """Does the spatial smoothing.

  This has not been updated with MATLAB's `new_way` branch, which enforces a
  1 iteration 3-tap FIR.

  This also does not support a 5-tap filter in the non-`new_way` branch, despite
  the code in `design_agc` and `design_fir_coeffs` to support it.

  Args:
    agc_hypers: The AGC coefficients for this state.
    weights: all the trainable weights.
    stage_state: The state of the AGC right now.

  Returns:
    A new stage stage object.
  """
  # Always do the default case to unblock the work on agc_step.
  # TODO(honglinyu): add the other cases back.
  n_iterations = agc_hypers.agc_spatial_iterations
  fir_coeffs = weights.agc_spatial_fir
  return jax.lax.fori_loop(
      0,
      n_iterations,
      lambda _, stage_state: (  # pylint: disable=g-long-lambda
          fir_coeffs[0] * _shift_right_one(stage_state)  # pyrefly: ignore[unsupported-operation]
          + fir_coeffs[1] * stage_state  # pyrefly: ignore[unsupported-operation]
          + fir_coeffs[2] * _shift_left_one(stage_state)  # pyrefly: ignore[unsupported-operation]
      ),
      stage_state,
  )


def cross_couple(
    hypers: CarfacHypers, weights: CarfacWeights, state: CarfacState
) -> CarfacState:
  """This function cross couples gain between multiple ears.

  There's no impact for this function in the case of monoaural input.

  Args:
    hypers: The hyperparameters for this carfac instance.
    weights: Calculated weights for this instance.
    state: Current state for this carfac instance.

  Returns:
    The state after AGC cross coupling between all the ears.
  """
  n_ears = len(hypers.ears)
  if n_ears <= 1:
    return state

  n_stages = len(hypers.ears[0].agc)

  # now cross-ear mix the stage that updated (leading stage at phase 0)
  this_stage_continue = True

  for stage in range(n_stages):
    this_stage_continue = jnp.logical_and(
        this_stage_continue, state.ears[0].agc[stage].decim_phase == 0
    )

    def _calc_stage_mix(stt, loop_stage=stage):
      # If the agc_mix_coeffs are <= 0, in numpy we continue through this loop.
      # in Jax we simply set the mix_coeff to 0 which makes this loop a no-op.
      mix_coeff = jnp.maximum(weights.ears[0].agc[loop_stage].agc_mix_coeffs, 0)
      this_stage_sum = 0
      for ear_index in range(n_ears):
        this_stage_sum += stt.ears[ear_index].agc[loop_stage].agc_memory
      this_stage_mean = this_stage_sum / len(hypers.ears)
      # now move everything to the mean.
      for ear_index in range(n_ears):
        stage_state = stt.ears[ear_index].agc[loop_stage].agc_memory
        stt.ears[ear_index].agc[loop_stage].agc_memory = (
            stage_state + mix_coeff * (this_stage_mean - stage_state)
        )
      return stt

    state = jax.lax.cond(
        this_stage_continue, _calc_stage_mix, lambda x: x, state
    )
  return state


def close_agc_loop(
    hypers: CarfacHypers, weights: CarfacWeights, state: CarfacState
) -> CarfacState:
  """Fastest decimated rate determines interp needed."""
  decim1 = hypers.ears[0].agc[0].decimation
  for ear, hypers_ear in enumerate(hypers.ears):
    undamping = 1 - state.ears[ear].agc[0].agc_memory  # stage 1 result
    undamping = undamping * weights.ears[ear].car.ohc_health
    # Update the target stage gain for the new damping:
    new_g = stage_g(weights.ears[ear].car, undamping)
    # set the deltas needed to get to the new damping:
    state.ears[ear].car.dzb_memory = (
        hypers_ear.car.zr_coeffs * undamping - state.ears[ear].car.zb_memory
    ) / decim1
    state.ears[ear].car.dg_memory = (
        new_g - state.ears[ear].car.g_memory
    ) / decim1
  return state


def run_sample(
    open_loop: bool,
    hypers: CarfacHypers,
    weights: CarfacWeights,
    state: CarfacState,
    input_wave: jnp.ndarray,
) -> Tuple[
    CarfacState,
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
]:
  """This function runs the entire CARFAC model with a single audio sample.

  Intended to be used with `jax.lax.scan` after partially applying `hypers` and
  `weights` using `functools.partial`. See `run_segment` for an example, and an
  example of how to use this function.

  Args:
    open_loop: whether to run CARFAC without the feedback.
    hypers: the coefficients of the CARFAC model.
    weights: the trainable weights of the CARFAC model.
    state: the *current* state of the CARFAC model.
    input_wave: the audio sample as an (n_ears,) array.

  Returns:
    updated_state: the *updated* state of the CARFAC model.
    output: a tuple of the following:
      naps: a (n_ch, n_ears) array of the neural activity pattern.
      naps_fibers: a (n_ch, n_fibertypes, n_ears) array of the neural activity
        of the different fiber types.
      bm: a (n_ch, n_ears) array of the basilar membrane motion.
      seg_ohc: a (n_ch, n_ears) array, identical to
        updated_state.ears[...].car.za_memory.
      seg_agc: a (n_ch, n_ears) array, identical to
        updated_state.ears[...].car.zb_memory.
  """
  n_ears = input_wave.shape[0]
  n_fibertypes = SynDesignParameters.n_classes

  # TODO(honglinyu): add more assertions using checkify.
  # if n_ears != cfp.n_ears:
  #   raise ValueError(
  #       'Bad number of input_waves channels (%d vs %d) passed to Run' %
  #       (n_ears, cfp.n_ears))

  n_ch = hypers.ears[0].car.n_ch

  naps = jnp.zeros((n_ch, n_ears))  # allocate space for result
  naps_fibers = jnp.zeros((n_ch, n_fibertypes, n_ears))
  bm = jnp.zeros((n_ch, n_ears))
  seg_ohc = jnp.zeros((n_ch, n_ears))
  seg_agc = jnp.zeros((n_ch, n_ears))
  agc_updated = False
  for ear in range(n_ears):
    car_out, state.ears[ear].car = car_step(
        input_wave[ear],
        hypers.ears[ear].car,
        weights.ears[ear].car,
        state.ears[ear].car,
    )

    # update IHC state & output on every time step, too
    ihc_out, v_recep, state.ears[ear].ihc = ihc_step(
        car_out,
        hypers.ears[ear].ihc,
        weights.ears[ear].ihc,
        state.ears[ear].ihc,
    )

    if hypers.ears[ear].syn.do_syn:
      ihc_out, firings, state.ears[ear].syn = syn_step(
          v_recep, weights.ears[ear].syn, state.ears[ear].syn
      )
      naps_fibers = naps_fibers.at[:, :, ear].set(firings)
    else:
      naps_fibers = naps_fibers.at[:, :, ear].set(
          jnp.zeros([jnp.shape(ihc_out)[0], n_fibertypes])
      )

    # run the AGC update step, decimating internally,
    agc_updated, state.ears[ear].agc = agc_step(
        ihc_out,
        hypers.ears[ear].agc,
        weights.ears[ear].agc,
        state.ears[ear].agc,
    )
    # save some output data:
    naps = naps.at[:, ear].set(ihc_out)
    bm = bm.at[:, ear].set(car_out)
    car_state = state.ears[ear].car
    seg_ohc = seg_ohc.at[:, ear].set(car_state.za_memory)
    seg_agc = seg_agc.at[:, ear].set(car_state.zb_memory)

  def close_agc_loop_helper(
      hypers: CarfacHypers, weights: CarfacWeights, state: CarfacState
  ) -> CarfacState:
    """A helper function to do some checkings before calling the real one."""
    # Handle multi-ears.
    state = cross_couple(hypers, weights, state)
    if not open_loop:
      return close_agc_loop(hypers, weights, state)
    else:
      return state

  state = jax.lax.cond(
      agc_updated,
      close_agc_loop_helper,
      lambda c, w, s: s,  # If agc isn't updated, returns the original state.
      hypers,
      weights,
      state,
  )

  return state, (
      naps,
      naps_fibers,
      bm,
      seg_ohc,
      seg_agc,
  )


class CarfacOutput(NamedTuple):
  """Output of the CARFAC model."""

  naps: jnp.ndarray
  naps_fibers: jnp.ndarray
  state: CarfacState
  bm: jnp.ndarray
  seg_ohc: jnp.ndarray
  seg_agc: jnp.ndarray


def run_segment(
    input_waves: jnp.ndarray,
    hypers: CarfacHypers,
    weights: CarfacWeights,
    state: CarfacState,
    open_loop: bool = False,
) -> CarfacOutput:
  """This function runs the entire CARFAC model.

  That is, filters a 1 or more channel
  sound input segment to make one or more neural activity patterns (naps)
  it can be called multiple times for successive segments of any length,
  as long as the returned cfp with modified state is passed back in each
  time.

  input_waves is a column vector if there's just one audio channel
  more generally, it has a row per time sample, a column per audio channel.

  naps has a row per time sample, a column per filterbank channel, and
  a layer per audio channel if more than 1.
  BM is basilar membrane motion (filter outputs before detection).

  the input_waves are assumed to be sampled at the same rate as the
  CARFAC is designed for; a resampling may be needed before calling this.

  The function works as an outer iteration on time, updating all the
  filters and AGC states concurrently, so that the different channels can
  interact easily.  The inner loops are over filterbank channels, and
  this level should be kept efficient.

  Args:
    input_waves: the audio input.
    hypers: all the coefficients of the model. It will be passed to all the
      JIT'ed functions as static variables.
    weights: all the trainable weights. It will not be changed.
    state: all the state of the CARFAC model. It will be updated and returned.
    open_loop: whether to run CARFAC without the feedback.

  Returns:
    naps: neural activity pattern
    naps_fibers: neural activity of different fibers
        (only populated with non-zeros when ihc_style equals "two_cap_with_syn")
    state: the updated state of the CARFAC model.
    BM: The basilar membrane motion
    seg_ohc & seg_agc are optional extra outputs useful for seeing what the
      ohc nonlinearity and agc are doing; both in terms of extra damping.
  """
  if len(input_waves.shape) < 2:
    input_waves = jnp.reshape(input_waves, (-1, 1))

  # A 2022 addition to make open-loop running behave:
  if open_loop:
    # zero the deltas:
    for ear_state in state.ears:
      ear_state.car.dzb_memory = jnp.zeros_like(ear_state.car.dzb_memory)
      ear_state.car.dg_memory = jnp.zeros_like(ear_state.car.dg_memory)

  state, (naps, naps_fibers, bm, seg_ohc, seg_agc) = jax.lax.scan(
      functools.partial(run_sample, open_loop, hypers, weights),
      state,
      input_waves,
  )

  return CarfacOutput(
      naps,
      naps_fibers,
      state,
      bm,
      seg_ohc,
      seg_agc,
  )


@functools.partial(
    jax.jit,
    static_argnames=(
        'hypers',
        'open_loop',
    ),
)
def run_segment_jit(
    input_waves: jnp.ndarray,
    hypers: CarfacHypers,
    weights: CarfacWeights,
    state: CarfacState,
    open_loop: bool = False,
) -> CarfacOutput:
  """A JITted version of run_segment for convenience.

  Care should be taken with the hyper parameters in hypers. If the hypers object
  is modified, jit recompilation _may_ not occur even though it should. The best
  way to account for this is to always make a deep copy of the hypers and modify
  those. Example usage if modifying the hypers (which most users should not):

  naps, _, _, _, _ = run_segment_jit(input, hypers, weights, state)

  hypers_copy = copy.deepcopy(hypers)
  hypers_jax2.ears[0].car.r1_coeffs /= 2.0
  naps, _, _, _, _ = run_segment_jit(input, hypers_copy, weights, state)

  If no modifications to the CarfacHypers are made, the same hypers object
  should be reused.

  As this JITted function is global, all calls will share the same *global*
  JIT cache, which may cause excessive memory usage if this is called with
  multiple different hypers or input shapes. Note that two seemingly identical
  hypers may be treated as different due to having different array references!

  Prefer compiling `run_segment` directly at the callsite, rather than using
  this wrapper, to ensure that the cache is cleared automatically upon garbage
  collection:

      segment_runner = jax.jit(functools.partial(run_segment, hypers=hypers))
      naps, _, _, _, _ = segment_runner(input, weights=weights, state=state)

  If this function must be used, use `run_segment_jit.clear_cache()` to clear
  the cache when needed.

  Args:
    input_waves: the audio input.
    hypers: all the coefficients of the model. It will be passed to all the
      JIT'ed functions as static variables.
    weights: all the trainable weights. It will not be changed.
    state: all the state of the CARFAC model. It will be updated and returned.
    open_loop: whether to run CARFAC without the feedback.

  Returns:
    naps: neural activity pattern
    naps_fibers: neural activity of the different fiber types
        (only populated with non-zeros when ihc_style equals "two_cap_with_syn")
    state: the updated state of the CARFAC model.
    BM: The basilar membrane motion
    seg_ohc & seg_agc are optional extra outputs useful for seeing what the
      ohc nonlinearity and agc are doing; both in terms of extra damping.
  """
  return run_segment(input_waves, hypers, weights, state, open_loop)


def run_segment_jit_in_chunks_notraceable(
    input_waves: jnp.ndarray,
    hypers: CarfacHypers,
    weights: CarfacWeights,
    state: CarfacState,
    open_loop: bool = False,
    segment_chunk_length: int = 32 * 48000,
) -> CarfacOutput:
  """Runs the jitted segment runner in segment groups.

  Running CARFAC on an audio segment this way is most useful when running
  CARFAC-JAX on a number of audio segments that have varying lengths. The
  implementation is completed by executing CARFAC-JAX on sub-segments in
  descending binary search lengths, and then concatenated back together.

  This implementation minimises the number of recompilations of the JAX code on
  inputs of different shapes, whilst still leveraging JAX compilation.
  Performance is slightly slower than a pure Jitted implementation, roughly
  20 percent on a regular CPU.

  Args:
    input_waves: The audio input.
    hypers: All the coefficients of the model. It will be passed to all the
      JIT'ed functions as static variables.
    weights: All the trainable weights. It will not be changed.
    state: All the state of the CARFAC model. It will be updated and returned.
    open_loop: Whether to run CARFAC without the feedback.
    segment_chunk_length: The chunk length, in samples, to use as the default
      largest chunk.

  Returns:
    naps: Neural activity pattern as a numpy array.
    state: The updated state of the CARFAC model.
    BM: The basilar membrane motion as a numpy array.
    seg_ohc & seg_agc are optional extra outputs useful for seeing what the
      ohc nonlinearity and agc are doing; both in terms of extra damping.

  Raises:
    RuntimeError: If this function is being JITTed, which it should not be.
  """
  # We add a check for tracer, until a superior fix is fixed. Tracked in
  # https://github.com/jax-ml/jax/issues/18544 .
  if isinstance(input_waves, jax.core.Tracer) or isinstance(
      weights, jax.core.Tracer
  ):
    raise RuntimeError("This function shouldn't be transformed by JAX.")
  segment_length = segment_chunk_length
  if len(input_waves.shape) < 2:
    input_waves = jnp.reshape(input_waves, (-1, 1))
  naps_out = []
  naps_fibers_out = []
  bm_out = []
  ohc_out = []
  agc_out = []
  # NOMUTANTS -- This is a performance optimization.
  while segment_length > 16:
    [n_samp, _] = input_waves.shape
    if n_samp >= segment_length:
      [current_waves, input_waves] = jnp.split(input_waves, [segment_length], 0)
      naps_jax, naps_fibers_jax, state, bm_jax, seg_ohc_jax, seg_agc_jax = (
          run_segment_jit(current_waves, hypers, weights, state, open_loop)
      )
      naps_out.append(naps_jax)
      naps_fibers_out.append(naps_fibers_jax)
      bm_out.append(bm_jax)
      ohc_out.append(seg_ohc_jax)
      agc_out.append(seg_agc_jax)
    else:
      segment_length //= 2
  [n_samp, _] = input_waves.shape
  # Take the last few items and just run them.
  if n_samp > 0:
    naps_jax, naps_fibers_jax, state, bm_jax, seg_ohc_jax, seg_agc_jax = (
        run_segment_jit(input_waves, hypers, weights, state, open_loop)
    )
    naps_out.append(naps_jax)
    naps_fibers_out.append(naps_fibers_jax)
    bm_out.append(bm_jax)
    ohc_out.append(seg_ohc_jax)
    agc_out.append(seg_agc_jax)
  naps_out = np.concatenate(naps_out, 0)
  naps_fibers_out = np.concatenate(naps_fibers_out, 0)
  bm_out = np.concatenate(bm_out, 0)
  ohc_out = np.concatenate(ohc_out, 0)
  agc_out = np.concatenate(agc_out, 0)
  return CarfacOutput(
      naps=naps_out,  # pyrefly: ignore[bad-argument-type]
      naps_fibers=naps_fibers_out,  # pyrefly: ignore[bad-argument-type]
      state=state,
      bm=bm_out,  # pyrefly: ignore[bad-argument-type]
      seg_ohc=ohc_out,  # pyrefly: ignore[bad-argument-type]
      seg_agc=agc_out,  # pyrefly: ignore[bad-argument-type]
  )
