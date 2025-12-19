#' Hamiltonian Monte Carlo (HMC) with leapfrog integrator
#'
#' Implements HMC for a multivariate target density \eqn{\pi(x)} (possibly unnormalized).
#' HMC introduces momentum \eqn{p \sim N(0, M)} and simulates Hamiltonian dynamics using
#' a leapfrog integrator, followed by a Metropolis correction.
#'
#' Hamiltonian:
#' \deqn{H(x,p) = -\log \pi(x) + \frac12 p^\top M^{-1} p.}
#'
#' Leapfrog updates (with step size \code{step_size} and \code{n_leapfrog} steps):
#' \deqn{p \leftarrow p + \frac{\epsilon}{2} \nabla \log\pi(x),}
#' \deqn{x \leftarrow x + \epsilon\, M^{-1} p,}
#' \deqn{p \leftarrow p + \frac{\epsilon}{2} \nabla \log\pi(x).}
#'
#' @param log_target Function returning \eqn{\log\pi(x)}. Signature: `log_target(x)` or `log_target(x, data)`.
#' @param grad_log_target Function returning gradient \eqn{\nabla \log\pi(x)} (length d).
#'   Signature: `grad_log_target(x)` or `grad_log_target(x, data)`.
#' @param x0 Initial state (numeric vector length d).
#' @param n_iter Total number of iterations.
#' @param step_size Leapfrog step size \eqn{\epsilon>0}.
#' @param n_leapfrog Number of leapfrog steps \eqn{L}.
#' @param mass Optional mass specification:
#'   - NULL: identity mass
#'   - numeric vector length d: diagonal mass
#'   - numeric matrix d x d: full SPD mass
#' @param data Optional object passed to functions when they accept it.
#' @param burnin Number of initial iterations discarded.
#' @param thin Keep every thin-th draw after burn-in.
#'
#' @return A list with `draws`, `accept_rate`, `n_accept`, `step_size`, `n_leapfrog`.
#'
#' @examples
#' # 2D standard normal: logpi = -0.5||x||^2, grad = -x
#' logpi <- function(x) -0.5 * sum(x^2)
#' grad  <- function(x) -x
#' out <- hmc(logpi, grad, x0 = c(5, -5), n_iter = 6000,
#'            step_size = 0.25, n_leapfrog = 20,
#'            burnin = 1000, thin = 2)
#' colMeans(out$draws)
#' out$accept_rate
#'
#' @export
hmc <- function(log_target, grad_log_target, x0, n_iter,
                step_size = 0.25, n_leapfrog = 20,
                mass = NULL,
                data = NULL, burnin = 0, thin = 1) {

  if (!is.function(log_target)) stop("log_target must be a function.")
  if (!is.function(grad_log_target)) stop("grad_log_target must be a function.")
  x0 <- as.numeric(x0)

  if (!is.null(mass)) {
    if (is.vector(mass)) mass <- as.numeric(mass)
    else mass <- as.matrix(mass)
  }

  hmc_cpp(log_target, grad_log_target, x0, n_iter,
          step_size, n_leapfrog, mass, data, burnin, thin)
}
