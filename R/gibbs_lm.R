#' Gibbs sampler for Bayesian linear regression (Normal-Inverse-Gamma)
#'
#' Model:
#' \deqn{y \mid \beta,\sigma^2 \sim N(X\beta, \sigma^2 I),}
#' \deqn{\beta \sim N(m_0, S_0),\qquad \sigma^2 \sim \mathrm{Inv\text{-}Gamma}(a_0,b_0).}
#'
#' The full conditionals are:
#' \deqn{\beta \mid \sigma^2,y \sim N(m_n, V_n),\quad
#' V_n = (S_0^{-1} + \sigma^{-2}X^\top X)^{-1},\;
#' m_n = V_n(S_0^{-1}m_0 + \sigma^{-2}X^\top y),}
#' \deqn{\sigma^2 \mid \beta,y \sim \mathrm{Inv\text{-}Gamma}(a_0+n/2,\; b_0 + \|y-X\beta\|^2/2).}
#'
#' @param y Numeric vector (length n).
#' @param X Numeric matrix (n x p).
#' @param n_iter Number of Gibbs iterations.
#' @param beta_init Initial value of beta (length p). Default: zeros.
#' @param sigma2_init Initial value of sigma2 (>0). Default: var(y).
#' @param m0 Prior mean of beta (length p). Default: zeros.
#' @param S0 Prior covariance of beta (p x p). Default: 100 * I.
#' @param a0,b0 Inverse-Gamma prior parameters (shape a0, rate b0) for sigma2.
#' @param burnin Number of initial iterations discarded.
#' @param thin Keep every thin-th draw after burn-in.
#'
#' @return A list with:
#' \itemize{
#' \item \code{beta_draws}: matrix (n_keep x p)
#' \item \code{sigma2_draws}: numeric vector (n_keep)
#' \item \code{burnin}, \code{thin}
#' }
#'
#' @examples
#' set.seed(1)
#' n <- 200; p <- 3
#' X <- cbind(1, matrix(rnorm(n*(p-1)), n, p-1))
#' beta_true <- c(0.5, -1, 2)
#' sigma2_true <- 1
#' y <- as.numeric(X %*% beta_true + rnorm(n, sd = sqrt(sigma2_true)))
#'
#' out <- gibbs_lm(y, X, n_iter = 5000, burnin = 1000, thin = 2)
#' colMeans(out$beta_draws)
#' mean(out$sigma2_draws)
#'
#' @export
gibbs_lm <- function(y, X, n_iter,
                     beta_init = NULL,
                     sigma2_init = NULL,
                     m0 = NULL,
                     S0 = NULL,
                     a0 = 2, b0 = 1,
                     burnin = 0, thin = 1) {

  y <- as.numeric(y)
  X <- as.matrix(X)
  n <- nrow(X); p <- ncol(X)

  if (length(y) != n) stop("length(y) must match nrow(X).")

  if (is.null(beta_init)) beta_init <- rep(0, p)
  if (is.null(sigma2_init)) sigma2_init <- stats::var(y)
  if (is.null(m0)) m0 <- rep(0, p)
  if (is.null(S0)) S0 <- diag(p) * 100

  gibbs_lm_cpp(y = y, X = X, n_iter = n_iter,
               beta_init = beta_init, sigma2_init = sigma2_init,
               m0 = m0, S0 = S0, a0 = a0, b0 = b0,
               burnin = burnin, thin = thin)
}
