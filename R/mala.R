#' Metropolis Adjusted Langevin Algorithm (MALA)
#'
#' Implements the Metropolis Adjusted Langevin Algorithm (MALA) for a
#' multivariate target density \eqn{\pi(x)} (possibly unnormalized).
#'
#' The MALA proposal is
#' \deqn{x' = x + \frac{h}{2} M \nabla \log \pi(x) + \sqrt{h}\,L z,\qquad z\sim N(0,I),\; LL^\top=M,}
#' where \eqn{h = \mathrm{step\_size}^2} and \eqn{M} is a symmetric positive definite
#' preconditioning matrix (default \eqn{M = I}).
#'
#' Because the proposal is generally non-symmetric, the MH acceptance probability uses
#' the proposal density ratio:
#' \deqn{\alpha = \min\left\{1,\exp\Big(\log\pi(x')-\log\pi(x)+\log q(x\mid x')-\log q(x'\mid x)\Big)\right\}.}
#'
#' @param log_target Function returning \eqn{\log\pi(x)}. Signature: `log_target(x)` or `log_target(x, data)`.
#' @param grad_log_target Function returning gradient \eqn{\nabla \log\pi(x)} as a numeric vector.
#'   Signature: `grad_log_target(x)` or `grad_log_target(x, data)`.
#' @param x0 Initial state (numeric vector length d).
#' @param n_iter Total number of iterations.
#' @param step_size Positive step size (controls discretization, h = step_size^2).
#' @param precond Optional SPD matrix M (d x d). Default: identity.
#' @param data Optional object passed to the functions when they accept it.
#' @param burnin Number of initial iterations discarded.
#' @param thin Keep every thin-th draw after burn-in.
#'
#' @return A list with `draws`, `accept_rate`, `n_accept`, `step_size`.
#'
#' @examples
#' # Target: 2D standard normal => logpi(x) = -0.5*||x||^2, grad = -x
#' logpi <- function(x) -0.5 * sum(x^2)
#' grad  <- function(x) -x
#' out <- mala(logpi, grad, x0 = c(0,0), n_iter = 6000, step_size = 0.7,
#'             burnin = 1000, thin = 2)
#' colMeans(out$draws)
#' out$accept_rate
#'
#' @export
mala <- function(log_target, grad_log_target, x0, n_iter,
                 step_size = 0.5, precond = NULL,
                 data = NULL, burnin = 0, thin = 1) {

  x0 <- as.numeric(x0)
  if (!is.function(log_target)) stop("log_target must be a function.")
  if (!is.function(grad_log_target)) stop("grad_log_target must be a function.")
  if (!is.null(precond)) precond <- as.matrix(precond)

  mala_cpp(log_target, grad_log_target, x0, n_iter, step_size, precond, data, burnin, thin)
}
