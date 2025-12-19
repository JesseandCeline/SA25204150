#' Random-walk Metropolis–Hastings (RWMH) sampler
#'
#' Implements a standard Metropolis–Hastings MCMC algorithm with a Gaussian
#' random-walk proposal. At iteration t, propose
#' \deqn{x' = x_t + L z, \quad z \sim N(0, I), \quad LL^\top = \Sigma,}
#' and accept with probability
#' \deqn{\alpha = \min\{1,\exp(\log\pi(x') - \log\pi(x_t))\}.}
#' The target density \eqn{\pi(x)} can be unnormalized; only log densities are required.
#'
#' @param log_target A function that returns the log target density.
#'   It should have signature `log_target(x)` or `log_target(x, data)`,
#'   where `x` is a numeric vector and the return value is a scalar.
#' @param x0 Initial state (numeric vector of length d).
#' @param n_iter Total number of MCMC iterations (including burn-in).
#' @param step_cov Proposal covariance matrix (d x d). If NULL, uses
#'   `proposal_sd^2 * I_d`.
#' @param proposal_sd Proposal standard deviation used only when `step_cov` is NULL.
#' @param data Optional object (typically a list) passed to `log_target(x, data)`.
#' @param burnin Number of initial iterations to discard.
#' @param thin Keep every `thin`-th draw after burn-in.
#'
#' @return A list with
#' \itemize{
#' \item `draws`: matrix of kept draws (n_keep x d), each row is one sample;
#' \item `accept_rate`: overall acceptance rate (between 0 and 1);
#' \item `n_accept`: number of accepted proposals.
#' }
#'
#' @details
#' Choosing `step_cov` (or `proposal_sd`) controls the mixing. Too small leads to slow exploration;
#' too large leads to low acceptance. In d dimensions, a commonly used heuristic for random-walk MH
#' is to tune acceptance rate to a moderate range (often around 0.2–0.4), but the optimal value
#' depends on the problem.
#'
#' This function calls a compiled Rcpp/RcppArmadillo backend for speed.
#'
#' @examples
#' # Target: standard normal in 1D
#' log_target <- function(x) dnorm(x[1], 0, 1, log = TRUE)
#' out <- rw_mh(log_target, x0 = 0, n_iter = 20000,
#'              proposal_sd = 1, burnin = 2000, thin = 5)
#' mean(out$draws[,1]); sd(out$draws[,1]); out$accept_rate
#'
#' @export

rw_mh <- function(log_target, x0, n_iter,
                  step_cov = NULL, proposal_sd = 1,
                  data = NULL, burnin = 0, thin = 1) {

  x0 <- as.numeric(x0)
  d <- length(x0)
  if (is.null(step_cov)) {
    step_cov <- diag(proposal_sd^2, d)
  } else {
    step_cov <- as.matrix(step_cov)
  }

  rw_mh_cpp(log_target, x0, n_iter, step_cov, data, burnin, thin)
}
