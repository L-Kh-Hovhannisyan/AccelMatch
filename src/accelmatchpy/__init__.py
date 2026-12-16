"""Experimental ground-motion spectral matching; SI units throughout."""
from .core import response_spectrum, ec8_target, generate_seed, match, diagnostics, MatchResult
from .baseline import correct_baseline
__version__ = '0.1.0.dev4'
from .io import read_at2
from .adaptive import match_adaptive, AdaptiveResult
