#include <Rcpp.h>
#include <cmath>
#include <algorithm>

using namespace Rcpp;

// -------------------------
// 基础索引（NumericMatrix 列主序）
// -------------------------
static inline double mat_get(const NumericMatrix& A, int i, int j) {
  return A[i + A.nrow() * j];
}
static inline void mat_set(NumericMatrix& A, int i, int j, double v) {
  A[i + A.nrow() * j] = v;
}

// -------------------------
// 向量工具
// -------------------------
static inline double dot_cpp(const NumericVector& a, const NumericVector& b) {
  const int d = a.size();
  double s = 0.0;
  for (int i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

// -------------------------
// 矩阵向量乘：y = A * x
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
// 下三角矩阵向量乘：y = L * z （只用 j<=i）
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
// 前代：解 L u = b，其中 L 为下三角
// -------------------------
static NumericVector forward_solve_tril(const NumericMatrix& L, const NumericVector& b) {
  const int d = L.nrow();
  NumericVector u(d);
  for (int i = 0; i < d; ++i) {
    double s = b[i];
    for (int j = 0; j < i; ++j) s -= mat_get(L, i, j) * u[j];
    double lii = mat_get(L, i, i);
    if (!std::isfinite(lii) || lii <= 0.0) stop("Invalid diagonal in forward solve.");
    u[i] = s / lii;
  }
  return u;
}

// -------------------------
// 纯 C++ Cholesky：A = L L'，返回下三角 L
// 不调用 LAPACK/BLAS；若非 SPD 则 false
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
        if (!std::isfinite(s) || s <= 0.0) return false;
        mat_set(L, i, j, std::sqrt(s));
      } else {
        double ljj = mat_get(L, j, j);
        if (!std::isfinite(ljj) || ljj <= 0.0) return false;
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
// 计算 MALA proposal 的 log q(y|x)（去掉常数项）
// q(y|x) = N( x + 0.5*h*M*g(x),  h*M )
// drop const: -0.5/h * || L^{-1} (y - x - 0.5*h*M*g_x) ||^2
// -------------------------
static inline double log_q_dropconst_cpp(const NumericVector& y,
                                         const NumericVector& x,
                                         const NumericVector& g_x,
                                         const NumericMatrix& M,
                                         const NumericMatrix& L, // chol(M,"lower")
                                         double h) {
  const int d = x.size();

  // delta = y - x - 0.5*h*(M*g_x)
  NumericVector Mg = matvec_cpp(M, g_x);
  NumericVector delta(d);
  for (int i = 0; i < d; ++i) delta[i] = y[i] - x[i] - 0.5 * h * Mg[i];

  // u = L^{-1} delta
  NumericVector u = forward_solve_tril(L, delta);
  double quad = dot_cpp(u, u);

  return -0.5 * quad / h;
}

// [[Rcpp::export]]
Rcpp::List mala_cpp(Rcpp::Function log_target,
                    Rcpp::Function grad_log_target,
                    Rcpp::NumericVector x0,
                    int n_iter,
                    double step_size,
                    Rcpp::Nullable<Rcpp::NumericMatrix> precond,
                    SEXP data,
                    int burnin = 0,
                    int thin = 1) {

  Rcpp::RNGScope scope;

  if (n_iter <= 1) stop("n_iter must be > 1.");
  if (step_size <= 0.0) stop("step_size must be > 0.");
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
    if (g.size() != d) stop("grad_log_target must return a vector of same length as x0.");
    return g;
  };

  // -------- Precondition M --------
  NumericMatrix M0(d, d);
  if (precond.isNotNull()) {
    NumericMatrix Mr(precond.get());
    if (Mr.nrow() != d || Mr.ncol() != d) stop("precond must be d x d.");
    M0 = Mr;
  } else {
    // identity
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        mat_set(M0, i, j, (i == j) ? 1.0 : 0.0);
  }

  // 对称化 + jitter
  NumericMatrix M = symmetrize_jitter(M0, 1e-10);

  // chol(M) -> L
  NumericMatrix L(d, d);
  if (!chol_lower_cpp(M, L))
    stop("precond (M) must be symmetric positive definite (custom chol failed).");

  const double h = step_size * step_size;

  // -------- storage --------
  const int start = std::min(burnin, n_iter - 1);
  const int kept  = ((n_iter - 1 - start) / thin) + 1;
  NumericMatrix draws(kept, d);

  NumericVector x = clone(x0);
  double logp = eval_logpi(x);
  if (!std::isfinite(logp)) stop("log_target(x0, ...) is not finite.");

  NumericVector g = eval_grad(x);

  int n_accept = 0;
  int k = 0;

  auto store_if_needed = [&](int it) {
    if (it >= start && ((it - start) % thin == 0)) {
      for (int j = 0; j < d; ++j) draws(k, j) = x[j];
      ++k;
    }
  };

  for (int it = 0; it < n_iter; ++it) {

    // propose: y = x + 0.5*h*M*g(x) + step_size * L * z
    NumericVector z(d);
    for (int j = 0; j < d; ++j) z[j] = R::rnorm(0.0, 1.0);

    NumericVector Mg = matvec_cpp(M, g);

    NumericVector mean(d);
    for (int j = 0; j < d; ++j) mean[j] = x[j] + 0.5 * h * Mg[j];

    NumericVector Lz = tril_matvec_cpp(L, z);

    NumericVector y(d);
    for (int j = 0; j < d; ++j) y[j] = mean[j] + step_size * Lz[j];

    double logp_y = eval_logpi(y);
    bool accept = false;

    NumericVector g_y;
    double log_alpha = -std::numeric_limits<double>::infinity();

    if (std::isfinite(logp_y)) {
      g_y = eval_grad(y);

      double log_q_yx = log_q_dropconst_cpp(y, x, g,   M, L, h);
      double log_q_xy = log_q_dropconst_cpp(x, y, g_y, M, L, h);

      log_alpha = (logp_y - logp) + (log_q_xy - log_q_yx);

      double u = R::runif(0.0, 1.0);
      if (std::log(u) < log_alpha) accept = true;
    }

    if (accept) {
      x = y;
      logp = logp_y;
      g = g_y;
      ++n_accept;
    }

    store_if_needed(it);
  }

  // 理论上 k == kept；这里不再额外裁剪，保持简单

  return Rcpp::List::create(
    Named("draws") = draws,
    Named("accept_rate") = (double)n_accept / (double)(n_iter - 1),
    Named("n_accept") = n_accept,
    Named("step_size") = step_size
  );
}
