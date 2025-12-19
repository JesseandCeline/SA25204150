// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
using namespace Rcpp;

// [[Rcpp::export]]
Rcpp::List rw_mh_cpp(Rcpp::Function log_target,
                     Rcpp::NumericVector x0,
                     int n_iter,
                     Rcpp::NumericMatrix step_cov,
                     SEXP data,   // 可以是 NULL 或 list
                     int burnin,
                     int thin) {

  Rcpp::RNGScope scope;

  if (n_iter <= 1) stop("n_iter must be > 1");
  if (burnin < 0) stop("burnin must be >= 0");
  if (thin < 1) stop("thin must be >= 1");

  arma::vec x_curr = Rcpp::as<arma::vec>(x0);
  int d = x_curr.n_elem;

  arma::mat cov = Rcpp::as<arma::mat>(step_cov);
  if ((int)cov.n_rows != d || (int)cov.n_cols != d)
    stop("step_cov must be a d x d matrix where d = length(x0)");

  arma::mat L;
  bool ok = arma::chol(L, cov, "lower");
  if (!ok) stop("step_cov is not positive definite (chol failed)");

  bool has_data = !Rf_isNull(data);
  Rcpp::RObject data_obj(data);

  auto eval_log = [&](const arma::vec& x)->double {
    Rcpp::NumericVector xr = Rcpp::wrap(x);
    if (has_data) return Rcpp::as<double>(log_target(xr, data_obj));
    return Rcpp::as<double>(log_target(xr));
  };

  arma::mat chain(d, n_iter);
  chain.col(0) = x_curr;

  double logp = eval_log(x_curr);
  int n_accept = 0;

  for (int it = 1; it < n_iter; ++it) {
    arma::vec z = arma::randn<arma::vec>(d);
    arma::vec prop = chain.col(it - 1) + L * z;

    double logp_prop = eval_log(prop);
    double log_alpha = logp_prop - logp;

    double u = R::runif(0.0, 1.0);
    if (std::log(u) < log_alpha) {
      chain.col(it) = prop;
      logp = logp_prop;
      n_accept++;
    } else {
      chain.col(it) = chain.col(it - 1);
    }
  }

  int start = std::min(burnin, n_iter - 1);
  int kept = 0;
  for (int i = start; i < n_iter; i += thin) kept++;

  arma::mat draws(d, kept);
  int k = 0;
  for (int i = start; i < n_iter; i += thin) {
    draws.col(k) = chain.col(i);
    k++;
  }

  double acc_rate = (n_iter > 1) ? (double)n_accept / (double)(n_iter - 1) : NA_REAL;

  return Rcpp::List::create(
    _["draws"] = draws.t(),   // kept x d
    _["accept_rate"] = acc_rate,
    _["n_accept"] = n_accept
  );
}
