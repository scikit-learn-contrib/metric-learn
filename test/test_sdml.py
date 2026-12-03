import numpy as np
import pytest

from metric_learn import sdml


@pytest.mark.parametrize("solver", ["scikit-learn", "skggm"])
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf])
def test_sdml_nonfinite_precision(monkeypatch, solver, invalid_value):
  precision = np.diag([1., invalid_value])
  use_skggm = solver == "skggm"
  monkeypatch.setattr(sdml, "HAS_SKGGM", use_skggm)
  if use_skggm:
    monkeypatch.setattr(sdml, "quic",
                        lambda *args, **kwargs: (precision,) + (None,) * 5,
                        raising=False)
  else:
    monkeypatch.setattr(sdml, "graphical_lasso",
                        lambda *args, **kwargs: (None, precision))
  pairs = [[[0., 0.], [2., 0.]], [[0., 0.], [0., 2.]],
           [[0., 0.], [0.1, 0.1]]]
  with pytest.raises(RuntimeError) as caught:
    sdml.SDML().fit(pairs, [1, 1, -1])
  assert solver in str(caught.value)
  assert "The solver returned a non-finite precision matrix." in str(
      caught.value)
