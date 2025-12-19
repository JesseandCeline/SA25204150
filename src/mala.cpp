// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

// 计算 MALA proposal 的（去掉常数项的）log q(y|x)
// q(y|x) = N( mean = x + 0.5*h*M*g(x),  cov = h*M ),  h = step_size^2
// 去掉 -0.5*d*log(2*pi) -0.5*log|hM| 常数后： -0.5/h * || L^{-1} (y - x - 0.5*h*M*g_x) ||^2
static inline double log_q_dropconst(const arma::vec& y,
                                     const arma::vec& x,
                                     const arma::vec& g_x,
                                     const arma::mat& M,
                                     const arma::mat& L,   // chol(M, "lower")
                                     double h) {
  arma::vec delta = y - x - 0.5 * h * (M * g_x);
  arma::vec u = arma::solve(arma::trimatl(L), delta); // u = L^{-1} delta
  double quad = arma::dot(u, u);
  return -0.5 * quad / h;
}

// [[Rcpp::export]]
Rcpp::List mala_cpp(Rcpp::Function log_target,
                    Rcpp::Function grad_log_target,
                    arma::vec x0,
                    int n_iter,
                    double step_size,
                    Rcpp::Nullable<Rcpp::NumericMatrix> precond,
                    SEXP data,
                    int burnin = 0,
                    int thin = 1) {

  Rcpp::RNGScope scope;

  if (n_iter <= 1) Rcpp::stop("n_iter must be > 1.");
  if (step_size <= 0.0) Rcpp::stop("step_size must be > 0.");
  if (burnin < 0) Rcpp::stop("burnin must be >= 0.");
  if (thin < 1) Rcpp::stop("thin must be >= 1.");

  int d = x0.n_elem;
  if (d < 1) Rcpp::stop("x0 must be non-empty.");

  bool has_data = !Rf_isNull(data);
  Rcpp::RObject data_obj(data);

  auto eval_logpi = [&](const arma::vec& x)->double {
    Rcpp::NumericVector xr = Rcpp::wrap(x);
    return has_data ? Rcpp::as<double>(log_target(xr, data_obj))
      : Rcpp::as<double>(log_target(xr));
  };

  auto eval_grad = [&](const arma::vec& x)->arma::vec {
    Rcpp::NumericVector xr = Rcpp::wrap(x);
    Rcpp::NumericVector gr = has_data ? Rcpp::as<Rcpp::NumericVector>(grad_log_target(xr, data_obj))
      : Rcpp::as<Rcpp::NumericVector>(grad_log_target(xr));
    if (gr.size() != d) Rcpp::stop("grad_log_target must return a vector of same length as x0.");
    return Rcpp::as<arma::vec>(gr);
  };

  // Precondition matrix M
  arma::mat M(d, d, arma::fill::eye);
  if (precond.isNotNull()) {
    Rcpp::NumericMatrix Mr(precond.get());
    if (Mr.nrow() != d || Mr.ncol() != d) Rcpp::stop("precond must be d x d.");
    M = Rcpp::as<arma::mat>(Mr);
  }
  M = 0.5 * (M + M.t());
  M += 1e-10 * arma::eye(d, d); // jitter

  arma::mat L;
  bool ok = arma::chol(L, M, "lower");
  if (!ok) Rcpp::stop("precond (M) must be symmetric positive definite (chol failed).");

  double h = step_size * step_size;

  // storage indices (burnin+thin)
  int start = std::min(burnin, n_iter - 1);
  int kept = 0;
  for (int it = start; it < n_iter; it += thin) kept++;

  arma::mat draws(kept, d, arma::fill::zeros);

  arma::vec x = x0;
  double logp = eval_logpi(x);
  arma::vec g = eval_grad(x);

  int n_accept = 0;
  int k = 0;

  for (int it = 0; it < n_iter; ++it) {

    // propose: y = x + 0.5*h*M*g(x) + step_size * L * z
    arma::vec z = arma::randn<arma::vec>(d);
    arma::vec mean = x + 0.5 * h * (M * g);
    arma::vec y = mean + step_size * (L * z);

    double logp_y = eval_logpi(y);
    arma::vec g_y = eval_grad(y);

    // MH correction (non-symmetric proposal)
    double log_q_yx = log_q_dropconst(y, x, g,   M, L, h);
    double log_q_xy = log_q_dropconst(x, y, g_y, M, L, h);

    double log_alpha = (logp_y - logp) + (log_q_xy - log_q_yx);

    if (std::log(R::runif(0.0, 1.0)) < log_alpha) {
      x = y;
      logp = logp_y;
      g = g_y;
      n_accept++;
    }

    if (it >= start && ((it - start) % thin == 0)) {
      draws.row(k) = x.t();
      k++;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("draws") = draws,
    Rcpp::Named("accept_rate") = (double)n_accept / (double)(n_iter - 1),
    Rcpp::Named("n_accept") = n_accept,
    Rcpp::Named("step_size") = step_size
  );
}
