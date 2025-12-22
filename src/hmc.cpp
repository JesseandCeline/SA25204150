#include <Rcpp.h>
#include <cmath>
#include <algorithm>
#include <limits>

using namespace Rcpp;

// -------------------------
// 基础：NumericMatrix 列主序访问
// -------------------------
static inline double mat_get(const NumericMatrix& A, int i, int j) {
  return A[i + A.nrow() * j];
}
static inline void mat_set(NumericMatrix& A, int i, int j, double v) {
  A[i + A.nrow() * j] = v;
}

static inline bool is_finite_double(double x) {
  return std::isfinite(x);
}

// -------------------------
// dot
// -------------------------
static inline double dot_cpp(const NumericVector& a, const NumericVector& b) {
  const int d = a.size();
  double s = 0.0;
  for (int i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

// -------------------------
// y = A * x
// -------------------------
static NumericVector matvec_cpp(const NumericMatrix& A, const NumericVector& x) {
  const int d = A.nrow();
  NumericVector y(d);
  for (int i = 0; i < d; ++i) {
    double s = 0.0;
    for (int j = 0; j < d; ++j) s += mat_get(A, i, j) * x[j];
    y[i] = s;
  }
  return y;
}

// -------------------------
// y = L * z, L 为下三角（只算 j<=i）
// -------------------------
static NumericVector tril_matvec_cpp(const NumericMatrix& L, const NumericVector& z) {
  const int d = L.nrow();
  NumericVector y(d);
  for (int i = 0; i < d; ++i) {
    double s = 0.0;
    for (int j = 0; j <= i; ++j) s += mat_get(L, i, j) * z[j];
    y[i] = s;
  }
  return y;
}

// -------------------------
// 前代：解 L u = b（L 下三角）
// -------------------------
static NumericVector forward_solve_tril(const NumericMatrix& L, const NumericVector& b) {
  const int d = L.nrow();
  NumericVector u(d);
  for (int i = 0; i < d; ++i) {
    double s = b[i];
    for (int j = 0; j < i; ++j) s -= mat_get(L, i, j) * u[j];
    double lii = mat_get(L, i, i);
    if (!is_finite_double(lii) || lii <= 0.0) stop("Invalid diagonal in forward solve.");
    u[i] = s / lii;
  }
  return u;
}

// -------------------------
// 回代：解 L^T v = u（利用 L 的转置结构）
// 等价于解 U v = u，其中 U 为上三角，U(i,j)=L(j,i)
// -------------------------
static NumericVector back_solve_Lt(const NumericMatrix& L, const NumericVector& u) {
  const int d = L.nrow();
  NumericVector v(d);
  for (int i = d - 1; i >= 0; --i) {
    double s = u[i];
    for (int j = i + 1; j < d; ++j) {
      // U(i,j) = L(j,i)
      s -= mat_get(L, j, i) * v[j];
    }
    double uii = mat_get(L, i, i); // U(i,i) = L(i,i)
    if (!is_finite_double(uii) || uii <= 0.0) stop("Invalid diagonal in back solve.");
    v[i] = s / uii;
  }
  return v;
}

// -------------------------
// 纯 C++ Cholesky：A = L L'，返回下三角 L
// 不用 LAPACK/BLAS；若非 SPD 则 false
// -------------------------
static bool chol_lower_cpp(const NumericMatrix& A, NumericMatrix& L) {
  const int d = A.nrow();
  if (A.ncol() != d) return false;

  std::fill(L.begin(), L.end(), 0.0);

  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = mat_get(A, i, j);
      for (int k = 0; k < j; ++k) s -= mat_get(L, i, k) * mat_get(L, j, k);

      if (i == j) {
        if (!is_finite_double(s) || s <= 0.0) return false;
        mat_set(L, i, j, std::sqrt(s));
      } else {
        double ljj = mat_get(L, j, j);
        if (!is_finite_double(ljj) || ljj <= 0.0) return false;
        mat_set(L, i, j, s / ljj);
      }
    }
  }
  return true;
}

// -------------------------
// 对称化 + jitter：M = 0.5(M + M') + jitter I
// -------------------------
static NumericMatrix symmetrize_jitter(const NumericMatrix& M_in, double jitter) {
  const int d = M_in.nrow();
  NumericMatrix M(d, d);

  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      double vij = 0.5 * (mat_get(M_in, i, j) + mat_get(M_in, j, i));
      mat_set(M, i, j, vij);
    }
  }
  for (int i = 0; i < d; ++i) mat_set(M, i, i, mat_get(M, i, i) + jitter);
  return M;
}

// -------------------------
// 全质量矩阵：v = M^{-1} p ，给定 L = chol(M) (lower)
// -------------------------
static NumericVector Minv_times_p_full(const NumericMatrix& L, const NumericVector& p) {
  NumericVector u = forward_solve_tril(L, p); // L u = p
  NumericVector v = back_solve_Lt(L, u);      // L^T v = u
  return v;
}

// -------------------------
// 全质量矩阵：p^T M^{-1} p
// -------------------------
static double quadform_Minv_full(const NumericMatrix& L, const NumericVector& p) {
  NumericVector v = Minv_times_p_full(L, p);
  return dot_cpp(p, v);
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

  if (n_iter <= 1) stop("n_iter must be > 1.");
  if (step_size <= 0.0) stop("step_size must be > 0.");
  if (n_leapfrog < 1) stop("n_leapfrog must be >= 1.");
  if (burnin < 0) stop("burnin must be >= 0.");
  if (thin < 1) stop("thin must be >= 1.");

  const int d = x0.size();
  if (d < 1) stop("x0 must be non-empty.");

  const bool has_data = !Rf_isNull(data);
  Rcpp::RObject data_obj(data);

  auto eval_logpi = [&](const NumericVector& x)->double {
    return has_data ? as<double>(log_target(x, data_obj))
      : as<double>(log_target(x));
  };

  auto eval_grad = [&](const NumericVector& x)->NumericVector {
    NumericVector g = has_data ? as<NumericVector>(grad_log_target(x, data_obj))
      : as<NumericVector>(grad_log_target(x));
    if (g.size() != d) stop("grad_log_target must return length d gradient.");
    return g;
  };

  // -------- 解析 mass：NULL / diag vector / full matrix --------
  bool mass_is_full = false;
  NumericVector mass_diag(d);      // diag(M)
  NumericVector inv_mass_diag(d);  // diag(M)^{-1}

  NumericMatrix M_full(d, d);
  NumericMatrix L_full(d, d); // chol(M_full)

  // 默认：mass = I
  for (int i = 0; i < d; ++i) {
    mass_diag[i] = 1.0;
    inv_mass_diag[i] = 1.0;
  }

  if (!Rf_isNull(mass)) {
    if (Rf_isMatrix(mass)) {
      NumericMatrix Mr(mass);
      if (Mr.nrow() != d || Mr.ncol() != d) stop("mass matrix must be d x d.");

      // 对称化 + jitter
      M_full = symmetrize_jitter(Mr, 1e-10);

      if (!chol_lower_cpp(M_full, L_full))
        stop("mass matrix must be symmetric positive definite (custom chol failed).");

      mass_is_full = true;
    } else {
      NumericVector mv(mass);
      if (mv.size() != d) stop("mass diag vector must have length d.");
      for (int i = 0; i < d; ++i) {
        if (!is_finite_double(mv[i]) || mv[i] <= 0.0) stop("mass diag entries must be > 0 and finite.");
        mass_diag[i] = mv[i];
        inv_mass_diag[i] = 1.0 / mv[i];
      }
      mass_is_full = false;
    }
  }

  // -------- 存储（burnin + thin）--------
  const int start = std::min(burnin, n_iter - 1);
  const int kept  = ((n_iter - 1 - start) / thin) + 1;
  NumericMatrix draws(kept, d);

  // -------- 主循环 --------
  NumericVector x = clone(x0);
  double logp = eval_logpi(x);
  if (!is_finite_double(logp)) stop("Initial log_target(x0) is not finite.");

  int n_accept = 0;
  int k_store = 0;

  auto store_if_needed = [&](int it) {
    if (it >= start && ((it - start) % thin == 0)) {
      for (int j = 0; j < d; ++j) draws(k_store, j) = x[j];
      ++k_store;
    }
  };

  for (int it = 0; it < n_iter; ++it) {

    // 1) sample momentum p ~ N(0, M)
    NumericVector z(d);
    for (int j = 0; j < d; ++j) z[j] = R::rnorm(0.0, 1.0);

    NumericVector p(d);
    if (mass_is_full) {
      // p = L * z
      p = tril_matvec_cpp(L_full, z);
    } else {
      for (int j = 0; j < d; ++j) p[j] = std::sqrt(mass_diag[j]) * z[j];
    }

    // 保存当前用于 MH 比较
    NumericVector x_curr = clone(x);
    NumericVector p_curr = clone(p);
    double logp_curr = logp;

    // 2) leapfrog integrate
    NumericVector g = eval_grad(x); // grad logpi(x)

    // p = p + 0.5*eps*g
    for (int j = 0; j < d; ++j) p[j] += 0.5 * step_size * g[j];

    for (int l = 0; l < n_leapfrog; ++l) {

      // v = M^{-1} p
      NumericVector v(d);
      if (mass_is_full) {
        v = Minv_times_p_full(L_full, p);
      } else {
        for (int j = 0; j < d; ++j) v[j] = inv_mass_diag[j] * p[j];
      }

      // x = x + eps*v
      for (int j = 0; j < d; ++j) x[j] += step_size * v[j];

      NumericVector g_new = eval_grad(x);

      if (l != n_leapfrog - 1) {
        for (int j = 0; j < d; ++j) p[j] += step_size * g_new[j];
      } else {
        for (int j = 0; j < d; ++j) p[j] += 0.5 * step_size * g_new[j];
      }
    }

    // momentum flip
    for (int j = 0; j < d; ++j) p[j] = -p[j];

    // 3) MH accept/reject
    double logp_prop = eval_logpi(x);

    bool accept = false;
    if (is_finite_double(logp_prop)) {

      double K_curr = 0.0;
      double K_prop = 0.0;

      if (mass_is_full) {
        K_curr = 0.5 * quadform_Minv_full(L_full, p_curr);
        K_prop = 0.5 * quadform_Minv_full(L_full, p);
      } else {
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < d; ++j) {
          s1 += p_curr[j] * p_curr[j] * inv_mass_diag[j];
          s2 += p[j]      * p[j]      * inv_mass_diag[j];
        }
        K_curr = 0.5 * s1;
        K_prop = 0.5 * s2;
      }

      double log_alpha = (logp_prop - K_prop) - (logp_curr - K_curr);
      if (std::log(R::runif(0.0, 1.0)) < log_alpha) accept = true;
    }

    if (accept) {
      logp = logp_prop;
      ++n_accept;
    } else {
      x = x_curr;
      p = p_curr;
      logp = logp_curr;
    }

    // store
    store_if_needed(it);
  }

  return Rcpp::List::create(
    Named("draws") = draws,
    Named("accept_rate") = (double)n_accept / (double)(n_iter - 1),
    Named("n_accept") = n_accept,
    Named("step_size") = step_size,
    Named("n_leapfrog") = n_leapfrog
  );
}
