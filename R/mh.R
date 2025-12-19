#' Metropolis--Hastings (MH) sampler with configurable proposal (C++ backend)
#'
#' This function implements the Metropolis--Hastings algorithm for a \emph{d}-dimensional
#' target distribution \eqn{\pi(x)} (possibly unnormalized). The user supplies a
#' log target density \code{log_target}, and chooses either a built-in Gaussian
#' random-walk proposal (\code{kernel = "random_walk"}) or a fully custom proposal
#' distribution (\code{kernel = "custom"}).
#'
#' @section Algorithm:
#' Given the current state \eqn{x_t}, propose \eqn{x'\sim q(\cdot\mid x_t)} and accept
#' with probability
#' \deqn{\alpha(x_t,x')=\min\left\{1,\exp\Big(\log\pi(x')-\log\pi(x_t)
#' +\log q(x_t\mid x')-\log q(x'\mid x_t)\Big)\right\}.}
#'
#' \strong{Random-walk kernel (built-in).}
#' The proposal is a Gaussian random walk
#' \deqn{x' = x_t + L z,\qquad z\sim N(0,I),\qquad LL^\top=\Sigma,}
#' i.e. \eqn{q(x'\mid x_t)=N(x_t,\Sigma)} with \eqn{\Sigma=\code{step_cov}} (or
#' \eqn{\Sigma=\code{proposal_sd}^2 I} if \code{step_cov} is \code{NULL}).
#' This proposal is symmetric, so \eqn{\log q(x_t\mid x')-\log q(x'\mid x_t)=0}
#' and the acceptance probability simplifies to
#' \deqn{\alpha(x_t,x')=\min\{1,\exp(\log\pi(x')-\log\pi(x_t))\}.}
#'
#' \strong{Custom kernel.}
#' The user provides:
#' \itemize{
#' \item \code{rproposal(x, ...)} (or \code{rproposal(x, data, ...)}) returning a proposed state
#'       \eqn{x'\sim q(\cdot\mid x)}.
#' \item \code{dproposal(y, x, ...)} (or \code{dproposal(y, x, data, ...)}) returning
#'       \eqn{\log q(y\mid x)}. This is required for non-symmetric proposals. If
#'       \code{dproposal} is \code{NULL}, symmetry is assumed.
#' }
#'
#' @param log_target Function returning the log target density.
#'   It must return a scalar. Supported signatures:
#'   \code{log_target(x)} or \code{log_target(x, data)} where \code{x} is a numeric vector.
#' @param x0 Initial state, a numeric vector of length \eqn{d}.
#' @param n_iter Total number of iterations (including burn-in).
#' @param kernel Proposal kernel. Either \code{"random_walk"} (Gaussian random walk) or
#'   \code{"custom"} (user-specified proposal).
#' @param step_cov For \code{kernel="random_walk"}: proposal covariance matrix (\eqn{d\times d}).
#'   If \code{NULL}, uses \code{proposal_sd^2 * I_d}.
#' @param proposal_sd For \code{kernel="random_walk"} when \code{step_cov} is \code{NULL}:
#'   scalar proposal standard deviation.
#' @param rproposal For \code{kernel="custom"}: proposal sampler. Must return a numeric vector
#'   of the same length as \code{x0}. Supported signatures:
#'   \code{rproposal(x)} or \code{rproposal(x, data)}.
#' @param dproposal For \code{kernel="custom"}: proposal log-density \code{log q(y|x)}.
#'   Supported signatures: \code{dproposal(y, x)} or \code{dproposal(y, x, data)}.
#'   If \code{NULL}, the proposal is assumed symmetric.
#' @param data Optional object passed to \code{log_target} (and to proposal functions when they accept it).
#' @param burnin Number of initial iterations to discard.
#' @param thin Keep every \code{thin}-th draw after burn-in.
#'
#' @return A list with:
#' \itemize{
#' \item \code{draws}: numeric matrix of kept draws (\eqn{n_{\mathrm{keep}}\times d}); rows are iterations.
#' \item \code{accept_rate}: overall acceptance rate (between 0 and 1).
#' \item \code{n_accept}: number of accepted proposals.
#' \item \code{kernel}: the kernel used (\code{"random_walk"} or \code{"custom"}).
#' }
#'
#' @details
#' \strong{Dimension.} The algorithm is fully multivariate. The dimension \eqn{d} is inferred from
#' \code{x0}. For the random-walk kernel, \code{step_cov} must be \eqn{d\times d}.
#'
#' \strong{Tuning.} For random-walk MH, mixing depends strongly on the scale of \code{step_cov}
#' (or \code{proposal_sd}). Too small leads to slow exploration; too large leads to low acceptance.
#'
#' \strong{Performance.} Both kernels use compiled C++ backends. The random-walk kernel additionally
#' uses a Cholesky factorization of \code{step_cov}.
#'
#' @examples
#' # 1D target: standard normal (random-walk)
#' set.seed(1)
#' logpi <- function(x) dnorm(x[1], 0, 1, log = TRUE)
#' out <- mh(logpi, x0 = 0, n_iter = 5000,
#'           kernel = "random_walk", proposal_sd = 1,
#'           burnin = 500, thin = 2)
#' mean(out$draws[,1]); sd(out$draws[,1]); out$accept_rate
#'
#' # 2D target: N(0, I) (random-walk)
#' set.seed(1)
#' logpi2 <- function(x) -0.5 * sum(x^2)
#' out2 <- mh(logpi2, x0 = c(0, 0), n_iter = 6000,
#'            kernel = "random_walk",
#'            step_cov = diag(2) * 1.0^2,
#'            burnin = 1000, thin = 2)
#' colMeans(out2$draws); out2$accept_rate
#'
#' # Custom independent proposal q(y) = N(0, 9I) (non-symmetric correction via dproposal)
#' set.seed(1)
#' rprop <- function(x) rnorm(length(x), 0, 3)
#' dprop <- function(y, x, data = NULL) sum(dnorm(y, 0, 3, log = TRUE))
#' out3 <- mh(logpi2, x0 = c(0, 0), n_iter = 6000,
#'            kernel = "custom", rproposal = rprop, dproposal = dprop,
#'            burnin = 1000, thin = 2)
#' out3$accept_rate
#'
#' @seealso \code{\link{rw_mh}} for a convenient wrapper of the random-walk MH kernel.
#' @export

mh <- function(log_target, x0, n_iter,
               kernel = c("random_walk", "custom"),
               step_cov = NULL, proposal_sd = 1,
               rproposal = NULL, dproposal = NULL,
               data = NULL, burnin = 0, thin = 1) {

  kernel <- match.arg(kernel)
  x0 <- as.numeric(x0)
  d <- length(x0)

  if (kernel == "random_walk") {
    if (is.null(step_cov)) step_cov <- diag(proposal_sd^2, d)
    else step_cov <- as.matrix(step_cov)

    # 走你现有的 RcppArmadillo 随机游走 MH（多维）
    return(rw_mh_cpp(log_target, x0, n_iter, step_cov, data, burnin, thin))
  }

  # custom：走新的 C++ 通用 MH
  if (!is.function(rproposal)) stop("kernel='custom' requires rproposal to be a function.")
  mh_custom_cpp(log_target, rproposal, dproposal, x0, n_iter, data, burnin, thin)
}
