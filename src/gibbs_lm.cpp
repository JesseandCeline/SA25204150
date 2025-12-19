// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

// ----------- 工具：采样多元正态 N(mu, Sigma) -----------
static inline arma::vec rmvnorm_chol(const arma::vec& mu, const arma::mat& chol_Sigma) {
  int p = mu.n_elem;
  arma::vec z = arma::randn<arma::vec>(p);
  return mu + chol_Sigma * z;  // chol_Sigma 是 Sigma 的下三角 Cholesky
}

// ----------- 工具：Inv-Gamma(a, b)（shape=a, scale?）
// 这里采用：sigma2 ~ Inv-Gamma(a, b) 等价于 1/sigma2 ~ Gamma(a, rate=b)
// so sigma2 = 1 / rgamma(a, rate=b)
static inline double rinvgamma(double a, double b) {
  double prec = R::rgamma(a, 1.0 / b); // R::rgamma(shape, scale) ; scale = 1/rate
  return 1.0 / prec;
}

// [[Rcpp::export]]
Rcpp::List gibbs_lm_cpp(const arma::vec& y,
                        const arma::mat& X,
                        int n_iter,
                        arma::vec beta_init,
                        double sigma2_init,
                        const arma::vec& m0,
                        const arma::mat& S0,
                        double a0,
                        double b0,
                        int burnin = 0,
                        int thin = 1) {

  Rcpp::RNGScope scope;

  int n = X.n_rows;
  int p = X.n_cols;

  if ((int)y.n_elem != n) Rcpp::stop("y length must match nrow(X).");
  if ((int)beta_init.n_elem != p) Rcpp::stop("beta_init length must match ncol(X).");
  if ((int)m0.n_elem != p) Rcpp::stop("m0 length must match ncol(X).");
  if ((int)S0.n_rows != p || (int)S0.n_cols != p) Rcpp::stop("S0 must be p x p.");
  if (n_iter <= 1) Rcpp::stop("n_iter must be > 1.");
  if (burnin < 0) Rcpp::stop("burnin must be >= 0.");
  if (thin < 1) Rcpp::stop("thin must be >= 1.");
  if (sigma2_init <= 0.0) Rcpp::stop("sigma2_init must be > 0.");
  if (a0 <= 0.0 || b0 <= 0.0) Rcpp::stop("a0 and b0 must be > 0.");

  // 预计算 S0^{-1}
  arma::mat S0_sym = 0.5 * (S0 + S0.t());
  arma::mat S0inv = arma::inv_sympd(S0_sym);

  arma::mat XtX = X.t() * X;
  arma::vec Xty = X.t() * y;

  // 保存抽样
  int start = std::min(burnin, n_iter - 1);
  int kept = 0;
  for (int it = start; it < n_iter; it += thin) kept++;

  arma::mat beta_draws(kept, p, arma::fill::zeros);
  arma::vec sigma2_draws(kept, arma::fill::zeros);

  arma::vec beta = beta_init;
  double sigma2 = sigma2_init;

  int k = 0;
  for (int it = 0; it < n_iter; ++it) {

    // ---- 1) beta | sigma2, y  ~ N(mn, Vn) ----
    // Vn = (S0^{-1} + (1/sigma2) X'X)^{-1}
    // mn = Vn( S0^{-1} m0 + (1/sigma2) X'y )
    arma::mat Q = S0inv + (1.0 / sigma2) * XtX;        // precision
    arma::mat Vn = arma::inv_sympd(0.5 * (Q + Q.t())); // covariance
    arma::vec mn = Vn * (S0inv * m0 + (1.0 / sigma2) * Xty);

    arma::mat cholV = arma::chol(0.5 * (Vn + Vn.t()), "lower");
    beta = rmvnorm_chol(mn, cholV);

    // ---- 2) sigma2 | beta, y  ~ Inv-Gamma(a0 + n/2, b0 + 0.5*RSS) ----
    arma::vec resid = y - X * beta;
    double rss = arma::dot(resid, resid);

    double a_post = a0 + 0.5 * n;
    double b_post = b0 + 0.5 * rss;

    sigma2 = rinvgamma(a_post, b_post);

    // ---- 保存（burnin + thin）----
    if (it >= start && ((it - start) % thin == 0)) {
      beta_draws.row(k) = beta.t();
      sigma2_draws(k) = sigma2;
      k++;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("beta_draws") = beta_draws,
    Rcpp::Named("sigma2_draws") = sigma2_draws,
    Rcpp::Named("burnin") = burnin,
    Rcpp::Named("thin") = thin
  );
}
