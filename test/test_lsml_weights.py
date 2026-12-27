import numpy as np
import pytest

from metric_learn import LSML


def _quadruplets(ab, cd):
  zeros = np.zeros_like(ab)
  return np.stack([ab, zeros, cd, zeros], axis=1)


@pytest.mark.parametrize('weights', [
  None, np.array([0.1, 0.2, 0.3, 0.4]), np.array([0., 0.2, 0.8, 0.])])
@pytest.mark.parametrize('prior', [
  'identity', np.array([[1.7, 0.15], [0.15, 1.1]])])
def test_lsml_gradient_matches_weighted_loss(weights, prior):
  ab = np.array([[2., 0.1], [0.5, 2.], [-1.5, 1.], [0.1, 0.2]])
  cd = np.array([[0.1, 1.], [0.5, 0.5], [0.4, -0.3], [1., 1.]])
  prior_arg = prior if isinstance(prior, str) else prior.copy()
  learner = LSML(prior=prior_arg, max_iter=1).fit(
    _quadruplets(ab, cd),
    weights=None if weights is None else weights.copy())
  prior_inv = np.eye(2) if isinstance(prior, str) else np.linalg.inv(prior)
  metric = np.array([[1.3, 0.2], [0.2, 0.9]])
  gradient = learner._gradient(metric, ab, cd, prior_inv)
  directions = [np.diag([1., 0.]), np.diag([0., 1.]),
                np.array([[0., 1.], [1., 0.]])]
  epsilon = 1e-6
  for direction in directions:
    plus, minus = metric + epsilon * direction, metric - epsilon * direction
    numerical = (learner._total_loss(plus, ab, cd, prior_inv) -
                 learner._total_loss(minus, ab, cd, prior_inv)) / (2 * epsilon)
    np.testing.assert_allclose(np.sum(gradient * direction), numerical,
                               rtol=1e-5, atol=1e-7)


def test_lsml_fit_improves_weighted_objective():
  ab = np.array([[2., 0.], [0., 3.]])
  cd = np.array([[0., 1.], [1., 0.]])
  learner = LSML(prior='identity', max_iter=200, tol=1e-8).fit(
    _quadruplets(ab, cd), weights=np.array([0.9, 0.1]))
  metric = learner.get_mahalanobis_matrix()
  reference = np.diag([0.8, 1.1])
  assert learner._total_loss(metric, ab, cd, np.eye(2)) < (
    learner._total_loss(reference, ab, cd, np.eye(2)))


def test_lsml_zero_weight_skips_zero_distance_comparison():
  ab = np.array([[2., 0.], [0., 3.]])
  cd = np.array([[0., 1.], [1., 0.]])
  comparisons = _quadruplets(ab, cd)
  ignored = np.array([[[0., 0.], [1., 1.], [2., 2.], [2., 2.]]])
  with np.errstate(divide='raise', invalid='raise'):
    reference = LSML(prior='identity', max_iter=5).fit(
      comparisons, weights=np.array([0.9, 0.1]))
    actual = LSML(prior='identity', max_iter=5).fit(
      np.concatenate([comparisons, ignored]), weights=np.array([0.9, 0.1, 0.]))
  np.testing.assert_allclose(actual.get_mahalanobis_matrix(),
                             reference.get_mahalanobis_matrix(), atol=1e-12)
