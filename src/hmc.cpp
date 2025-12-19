// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

static inline bool is_finite_double(double x) {
  return std::isfinite(x);
}

// 对全质量矩阵 M：给定其 Cholesky L (lower)，计算 v = M^{-1} p
static inline arma::vec Minv_times_p_full(const arma::mat& L, const arma::vec& p) {
  // solve L u = p, then solve L^T v = u
  arma::vec u = arma::solve(arma::trimatl(L), p);
  arma::vec v = arma::solve(arma::trimatu(L.t()), u);
  return v;
}

// 对全质量矩阵 M：计算 p^T M^{-1} p
static inline double quadform_Minv_full(const arma::mat& L, const arma::vec& p) {
  arma::vec v = Minv_times_p_full(L, p);
  return arma::dot(p, v);
}

// [[Rcpp::export]]
Rcpp::List hmc_cpp(Rcpp::Function log_target,
                   Rcpp::Function grad_log_target,
                   Rcpp::NumericVector x0,
                   int n_iter,
                   double step_size,
                   int n_leapfrog,
                   SEXP mass,     // NULL / numeric vector (diag) / numeric matrix (full)
                   SEXP data,
                   int burnin = 0,
                   int thin = 1) {

  Rcpp::RNGScope scope;

  if (n_iter <= 1) Rcpp::stop("n_iter must be > 1.");
  if (step_size <= 0.0) Rcpp::stop("step_size must be > 0.");
  if (n_leapfrog < 1) Rcpp::stop("n_leapfrog must be >= 1.");
  if (burnin < 0) Rcpp::stop("burnin must be >= 0.");
  if (thin < 1) Rcpp::stop("thin must be >= 1.");

  int d = x0.size();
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
    if (gr.size() != d) Rcpp::stop("grad_log_target must return length d gradient.");
    return Rcpp::as<arma::vec>(gr);
  };

  // -------- 解析 mass：NULL / diag vector / full matrix --------
  bool mass_is_diag = true;
  arma::vec mass_diag(d, arma::fill::ones);
  arma::vec inv_mass_diag(d, arma::fill::ones);

  bool mass_is_full = false;
  arma::mat M_full;
  arma::mat L_full; // chol(M_full, lower)

  if (!Rf_isNull(mass)) {
    if (Rf_isMatrix(mass)) {
      // full matrix
      Rcpp::NumericMatrix Mr(mass);
      if (Mr.nrow() != d || Mr.ncol() != d) Rcpp::stop("mass matrix must be d x d.");
      M_full = Rcpp::as<arma::mat>(Mr);
      M_full = 0.5 * (M_full + M_full.t());
      M_full += 1e-10 * arma::eye(d, d);

      bool ok = arma::chol(L_full, M_full, "lower");
      if (!ok) Rcpp::stop("mass matrix must be symmetric positive definite (chol failed).");

      mass_is_full = true;
      mass_is_diag = false;
    } else {
      // treat as vector
      Rcpp::NumericVector mv(mass);
      if (mv.size() != d) Rcpp::stop("mass diag vector must have length d.");
      mass_diag = Rcpp::as<arma::vec>(mv);
      if (arma::any(mass_diag <= 0.0)) Rcpp::stop("mass diag entries must be > 0.");
      inv_mass_diag = 1.0 / mass_diag;
      mass_is_diag = true;
      mass_is_full = false;
    }
  }

  // -------- 结果存储（burnin + thin）--------
  int start = std::min(burnin, n_iter - 1);
  int kept = 0;
  for (int it = start; it < n_iter; it += thin) kept++;

  Rcpp::NumericMatrix draws(kept, d);

  // -------- 主循环 --------
  arma::vec x = Rcpp::as<arma::vec>(x0);
  double logp = eval_logpi(x);
  if (!is_finite_double(logp)) Rcpp::stop("Initial log_target(x0) is not finite.");

  int n_accept = 0;
  int k = 0;

  for (int it = 0; it < n_iter; ++it) {

    // 1) sample momentum p ~ N(0, M)
    arma::vec z = arma::randn<arma::vec>(d);
    arma::vec p;
    if (mass_is_full) {
      p = L_full * z; // cov = M
    } else {
      p = arma::sqrt(mass_diag) % z; // elementwise
    }

    // 保存当前用于 MH 比较
    arma::vec x_curr = x;
    arma::vec p_curr = p;
    double logp_curr = logp;

    // 2) leapfrog integrate
    arma::vec g = eval_grad(x);              // grad logpi(x)
    p = p + 0.5 * step_size * g;             // half step for p

    for (int l = 0; l < n_leapfrog; ++l) {
      // full step for x: x += eps * M^{-1} p
      arma::vec v = mass_is_full ? Minv_times_p_full(L_full, p)
        : (inv_mass_diag % p);
      x = x + step_size * v;

      // full step for p except last
      arma::vec g_new = eval_grad(x);
      if (l != n_leapfrog - 1) {
        p = p + step_size * g_new;
      } else {
        p = p + 0.5 * step_size * g_new; // final half step
      }
    }

    // momentum flip to make proposal reversible
    p = -p;

    // 3) MH accept/reject
    double logp_prop = eval_logpi(x);

    bool accept = false;
    if (is_finite_double(logp_prop)) {
      double K_curr = 0.5 * (mass_is_full ? quadform_Minv_full(L_full, p_curr)
                               : arma::dot(p_curr % inv_mass_diag, p_curr));
      double K_prop = 0.5 * (mass_is_full ? quadform_Minv_full(L_full, p)
                               : arma::dot(p % inv_mass_diag, p));

      double log_alpha = (logp_prop - K_prop) - (logp_curr - K_curr);

      if (std::log(R::runif(0.0, 1.0)) < log_alpha) accept = true;
    }

    if (accept) {
      logp = logp_prop;
      n_accept++;
    } else {
      x = x_curr;
      p = p_curr;
      logp = logp_curr;
    }

    // store
    if (it >= start && ((it - start) % thin == 0)) {
      for (int j = 0; j < d; ++j) draws(k, j) = x[j];
      k++;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("draws") = draws,
    Rcpp::Named("accept_rate") = (double)n_accept / (double)(n_iter - 1),
    Rcpp::Named("n_accept") = n_accept,
    Rcpp::Named("step_size") = step_size,
    Rcpp::Named("n_leapfrog") = n_leapfrog
  );
}
