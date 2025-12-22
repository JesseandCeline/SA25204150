#include <Rcpp.h>
#include <cmath>
#include <vector>
#include <limits>

using namespace Rcpp;

// --------- 工具：取矩阵元素（R 的 NumericMatrix 是列主序）---------
static inline double mat_get(const NumericMatrix& A, int i, int j) {
  return A[i + A.nrow() * j];
}
static inline void mat_set(NumericMatrix& A, int i, int j, double v) {
  A[i + A.nrow() * j] = v;
}

// --------- 纯 C++ Cholesky：A = L L'，返回 lower-triangular L ---------
// 不调用任何 LAPACK/BLAS；若非正定则返回 false
static bool chol_lower_cpp(const NumericMatrix& A, NumericMatrix& L) {
  const int d = A.nrow();
  if (A.ncol() != d) return false;

  // 初始化 L = 0
  std::fill(L.begin(), L.end(), 0.0);

  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = mat_get(A, i, j);

      // s -= sum_{k=0}^{j-1} L(i,k)*L(j,k)
      for (int k = 0; k < j; ++k) {
        s -= mat_get(L, i, k) * mat_get(L, j, k);
      }

      if (i == j) {
        if (!(std::isfinite(s)) || s <= 0.0) return false;
        mat_set(L, i, j, std::sqrt(s));
      } else {
        double ljj = mat_get(L, j, j);
        if (!(std::isfinite(ljj)) || ljj <= 0.0) return false;
        mat_set(L, i, j, s / ljj);
      }
    }
  }
  return true;
}

// [[Rcpp::export]]
Rcpp::List rw_mh_cpp(Rcpp::Function log_target,
                     Rcpp::NumericVector x0,
                     int n_iter,
                     Rcpp::NumericMatrix step_cov,
                     SEXP data,   // NULL 或 list 都行
                     int burnin,
                     int thin) {

  Rcpp::RNGScope scope;

  if (n_iter <= 1) stop("n_iter must be > 1");
  if (burnin < 0) stop("burnin must be >= 0");
  if (thin < 1) stop("thin must be >= 1");

  const int d = x0.size();
  if (d <= 0) stop("x0 must have positive length");

  if (step_cov.nrow() != d || step_cov.ncol() != d)
    stop("step_cov must be a d x d matrix where d = length(x0)");

  // 纯 C++ Cholesky
  NumericMatrix L(d, d);
  if (!chol_lower_cpp(step_cov, L))
    stop("step_cov is not positive definite (custom chol failed)");

  const bool has_data = !Rf_isNull(data);
  Rcpp::RObject data_obj(data);

  auto eval_log = [&](const NumericVector& x)->double {
    if (has_data) return Rcpp::as<double>(log_target(x, data_obj));
    return Rcpp::as<double>(log_target(x));
  };

  // 初始点
  NumericVector x_curr = clone(x0);
  double logp = eval_log(x_curr);
  if (!std::isfinite(logp)) stop("log_target(x0, ...) is not finite");

  int n_accept = 0;

  // 计算保存的样本数量（与原逻辑一致：从 start 到 n_iter-1，每 thin 取一次）
  const int start = std::min(burnin, n_iter - 1);
  const int kept  = ( (n_iter - 1 - start) / thin ) + 1;

  NumericMatrix draws(kept, d);
  int k_store = 0;

  auto maybe_store = [&](int it) {
    if (it >= start && ((it - start) % thin == 0)) {
      for (int j = 0; j < d; ++j) draws(k_store, j) = x_curr[j];
      ++k_store;
    }
  };

  // it = 0 是否保存
  maybe_store(0);

  // 主循环
  NumericVector z(d), y(d), x_prop(d);

  for (int it = 1; it < n_iter; ++it) {

    // z ~ N(0, I)
    for (int j = 0; j < d; ++j) z[j] = R::rnorm(0.0, 1.0);

    // y = L * z （L 为下三角）
    for (int i = 0; i < d; ++i) {
      double s = 0.0;
      for (int j = 0; j <= i; ++j) {
        s += mat_get(L, i, j) * z[j];
      }
      y[i] = s;
    }

    // x_prop = x_curr + y
    for (int j = 0; j < d; ++j) x_prop[j] = x_curr[j] + y[j];

    double logp_prop = eval_log(x_prop);

    // 若目标函数异常，直接拒绝
    bool accept = false;
    if (std::isfinite(logp_prop)) {
      double log_alpha = logp_prop - logp;
      double u = R::runif(0.0, 1.0);
      if (std::log(u) < log_alpha) accept = true;
    }

    if (accept) {
      x_curr = x_prop;
      logp = logp_prop;
      ++n_accept;
    }
    // else: x_curr 不变

    maybe_store(it);
  }

  // 容错：理论上应当完全相等
  if (k_store != kept) {
    // 发生这种情况通常是参数异常（但 start 已被截断，所以很少见）
    // 这里保守返回已存的部分
    NumericMatrix draws2(k_store, d);
    for (int i = 0; i < k_store; ++i)
      for (int j = 0; j < d; ++j)
        draws2(i, j) = draws(i, j);
    draws = draws2;
  }

  double acc_rate = (double)n_accept / (double)(n_iter - 1);

  return Rcpp::List::create(
    _["draws"] = draws,        // kept x d（每行一个样本）
    _["accept_rate"] = acc_rate,
    _["n_accept"] = n_accept
  );
}
