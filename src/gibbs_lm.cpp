#include <Rcpp.h>
#include <cmath>
#include <algorithm>

using namespace Rcpp;

// -------------------------
// 工具：finite
// -------------------------
static inline bool is_finite_double(double x) {
  return std::isfinite(x);
}

// -------------------------
// 工具：Inv-Gamma(a, b)
// 采用：sigma2 ~ Inv-Gamma(a,b)  <=>  1/sigma2 ~ Gamma(a, rate=b)
// R::rgamma(shape, scale) ; scale = 1/rate = 1/b
// -------------------------
static inline double rinvgamma(double a, double b) {
  double prec = R::rgamma(a, 1.0 / b);
  return 1.0 / prec;
}

// -------------------------
// 基础：NumericMatrix 列主序访问
// -------------------------
static inline double mat_get(const NumericMatrix& A, int i, int j) {
  return A[i + A.nrow() * j];
}
static inline void mat_set(NumericMatrix& A, int i, int j, double v) {
  A[i + A.nrow() * j] = v;
}

// -------------------------
// 向量点积
// -------------------------
static inline double dot_cpp(const NumericVector& a, const NumericVector& b) {
  int n = a.size();
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

// -------------------------
// 纯 C++ Cholesky：A = L L'，返回下三角 L
// 不依赖 LAPACK/BLAS；若非 SPD 则 false
// -------------------------
static bool chol_lower_cpp(const NumericMatrix& A, NumericMatrix& L) {
  const int p = A.nrow();
  if (A.ncol() != p) return false;

  std::fill(L.begin(), L.end(), 0.0);

  for (int i = 0; i < p; ++i) {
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
// 前代：解 L u = b（L 下三角）
// -------------------------
static NumericVector forward_solve_tril(const NumericMatrix& L, const NumericVector& b) {
  const int p = L.nrow();
  NumericVector u(p);

  for (int i = 0; i < p; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= mat_get(L, i, k) * u[k];
    double lii = mat_get(L, i, i);
    if (!is_finite_double(lii) || lii <= 0.0) stop("Invalid diagonal in forward solve.");
    u[i] = s / lii;
  }
  return u;
}

// -------------------------
// 回代：解 L^T x = u
// 等价于上三角 U x = u，其中 U(i,j) = L(j,i)
// -------------------------
static NumericVector back_solve_Lt(const NumericMatrix& L, const NumericVector& u) {
  const int p = L.nrow();
  NumericVector x(p);

  for (int i = p - 1; i >= 0; --i) {
    double s = u[i];
    for (int j = i + 1; j < p; ++j) {
      s -= mat_get(L, j, i) * x[j];
    }
    double dii = mat_get(L, i, i);
    if (!is_finite_double(dii) || dii <= 0.0) stop("Invalid diagonal in back solve.");
    x[i] = s / dii;
  }
  return x;
}

// -------------------------
// 对称化 + jitter：A = 0.5(A + A') + jitter I
// -------------------------
static NumericMatrix symmetrize_jitter(const NumericMatrix& A_in, double jitter) {
  const int p = A_in.nrow();
  NumericMatrix A(p, p);

  for (int i = 0; i < p; ++i) {
    for (int j = 0; j < p; ++j) {
      double v = 0.5 * (mat_get(A_in, i, j) + mat_get(A_in, j, i));
      mat_set(A, i, j, v);
    }
  }
  for (int i = 0; i < p; ++i) mat_set(A, i, i, mat_get(A, i, i) + jitter);
  return A;
}

// -------------------------
// 计算 XtX = X'X, Xty = X'y
// X: n x p
// -------------------------
static void crossprod_XtX_Xty(const NumericMatrix& X,
                              const NumericVector& y,
                              NumericMatrix& XtX,
                              NumericVector& Xty) {
  const int n = X.nrow();
  const int p = X.ncol();

  // init
  std::fill(XtX.begin(), XtX.end(), 0.0);
  std::fill(Xty.begin(), Xty.end(), 0.0);

  for (int i = 0; i < n; ++i) {
    // 取出第 i 行的 X(i, :)
    for (int a = 0; a < p; ++a) {
      double xia = X(i, a);
      Xty[a] += xia * y[i];
      for (int b = 0; b <= a; ++b) {
        XtX(a, b) += xia * X(i, b);
      }
    }
  }
  // 填上三角
  for (int a = 0; a < p; ++a) {
    for (int b = 0; b < a; ++b) {
      XtX(b, a) = XtX(a, b);
    }
  }
}

// -------------------------
// 计算 resid = y - X beta，返回 RSS = sum resid^2
// -------------------------
static double rss_y_Xbeta(const NumericVector& y,
                          const NumericMatrix& X,
                          const NumericVector& beta) {
  const int n = X.nrow();
  const int p = X.ncol();
  double rss = 0.0;

  for (int i = 0; i < n; ++i) {
    double xb = 0.0;
    for (int j = 0; j < p; ++j) xb += X(i, j) * beta[j];
    double r = y[i] - xb;
    rss += r * r;
  }
  return rss;
}

// -------------------------
// 从 N(m, Q^{-1}) 采样：
// 令 Q = L L' (L = chol(Q)), 则若 z~N(0,I)
// 解 L' v = z, 则 v ~ N(0, Q^{-1})
// 返回 m + v
// -------------------------
static NumericVector rmvnorm_precision(const NumericVector& m,
                                       const NumericMatrix& L) {
  const int p = m.size();
  NumericVector z(p);
  for (int i = 0; i < p; ++i) z[i] = R::rnorm(0.0, 1.0);

  // 解 L' v = z
  // 回代：U v = z, U(i,j)=L(j,i)
  NumericVector v(p);
  for (int i = p - 1; i >= 0; --i) {
    double s = z[i];
    for (int j = i + 1; j < p; ++j) s -= mat_get(L, j, i) * v[j];
    double dii = mat_get(L, i, i);
    if (!is_finite_double(dii) || dii <= 0.0) stop("Invalid diagonal in rmvnorm_precision.");
    v[i] = s / dii;
  }

  NumericVector out(p);
  for (int i = 0; i < p; ++i) out[i] = m[i] + v[i];
  return out;
}

// [[Rcpp::export]]
Rcpp::List gibbs_lm_cpp(const Rcpp::NumericVector& y,
                        const Rcpp::NumericMatrix& X,
                        int n_iter,
                        Rcpp::NumericVector beta_init,
                        double sigma2_init,
                        const Rcpp::NumericVector& m0,
                        const Rcpp::NumericMatrix& S0,
                        double a0,
                        double b0,
                        int burnin = 0,
                        int thin = 1) {

  Rcpp::RNGScope scope;

  const int n = X.nrow();
  const int p = X.ncol();

  if (y.size() != n) stop("y length must match nrow(X).");
  if (beta_init.size() != p) stop("beta_init length must match ncol(X).");
  if (m0.size() != p) stop("m0 length must match ncol(X).");
  if (S0.nrow() != p || S0.ncol() != p) stop("S0 must be p x p.");
  if (n_iter <= 1) stop("n_iter must be > 1.");
  if (burnin < 0) stop("burnin must be >= 0.");
  if (thin < 1) stop("thin must be >= 1.");
  if (sigma2_init <= 0.0) stop("sigma2_init must be > 0.");
  if (a0 <= 0.0 || b0 <= 0.0) stop("a0 and b0 must be > 0.");

  // -------- 预计算 XtX, Xty --------
  NumericMatrix XtX(p, p);
  NumericVector Xty(p);
  crossprod_XtX_Xty(X, y, XtX, Xty);

  // -------- 预计算 S0^{-1}（用 chol 解）--------
  // S0inv = inv(S0) = inv(L0') inv(L0) ，通过逐列解 e_j
  NumericMatrix S0_sym = symmetrize_jitter(S0, 1e-12);
  NumericMatrix L0(p, p);
  if (!chol_lower_cpp(S0_sym, L0)) stop("S0 must be symmetric positive definite (custom chol failed).");

  NumericMatrix S0inv(p, p);
  // for each column j: solve S0 x = e_j
  for (int j = 0; j < p; ++j) {
    NumericVector e(p); e[j] = 1.0;

    NumericVector u = forward_solve_tril(L0, e);
    NumericVector xcol = back_solve_Lt(L0, u);

    for (int i = 0; i < p; ++i) S0inv(i, j) = xcol[i];
  }
  // 对称化一下数值误差
  for (int i = 0; i < p; ++i)
    for (int j = 0; j < p; ++j)
      S0inv(i, j) = 0.5 * (S0inv(i, j) + S0inv(j, i));

  // -------- 存储（burnin + thin）--------
  const int start = std::min(burnin, n_iter - 1);
  const int kept  = ((n_iter - 1 - start) / thin) + 1;

  NumericMatrix beta_draws(kept, p);
  NumericVector sigma2_draws(kept);

  // -------- 初始化 --------
  NumericVector beta = clone(beta_init);
  double sigma2 = sigma2_init;

  int k = 0;

  for (int it = 0; it < n_iter; ++it) {

    // ---- 1) beta | sigma2, y ----
    // Q = S0^{-1} + (1/sigma2) XtX
    // b = S0^{-1} m0 + (1/sigma2) Xty
    NumericMatrix Q(p, p);
    NumericVector b(p);

    // 计算 S0inv*m0
    NumericVector S0inv_m0(p);
    for (int i = 0; i < p; ++i) {
      double s = 0.0;
      for (int j = 0; j < p; ++j) s += S0inv(i, j) * m0[j];
      S0inv_m0[i] = s;
    }

    const double inv_s2 = 1.0 / sigma2;

    for (int i = 0; i < p; ++i) {
      b[i] = S0inv_m0[i] + inv_s2 * Xty[i];
      for (int j = 0; j < p; ++j) {
        Q(i, j) = S0inv(i, j) + inv_s2 * XtX(i, j);
      }
    }

    // 数值对称化 + jitter，确保 SPD（通常不需要很大）
    Q = symmetrize_jitter(Q, 1e-12);

    // chol(Q) -> LQ
    NumericMatrix LQ(p, p);
    if (!chol_lower_cpp(Q, LQ)) stop("Posterior precision Q is not SPD (custom chol failed).");

    // mn = Q^{-1} b ：解 Q mn = b
    // 先解 LQ u = b，再解 LQ' mn = u
    NumericVector u = forward_solve_tril(LQ, b);
    NumericVector mn = back_solve_Lt(LQ, u);

    // beta ~ N(mn, Q^{-1})
    beta = rmvnorm_precision(mn, LQ);

    // ---- 2) sigma2 | beta, y ----
    double rss = rss_y_Xbeta(y, X, beta);

    double a_post = a0 + 0.5 * n;
    double b_post = b0 + 0.5 * rss;

    sigma2 = rinvgamma(a_post, b_post);

    // ---- 存储 ----
    if (it >= start && ((it - start) % thin == 0)) {
      for (int j = 0; j < p; ++j) beta_draws(k, j) = beta[j];
      sigma2_draws[k] = sigma2;
      ++k;
    }
  }

  return Rcpp::List::create(
    Named("beta_draws") = beta_draws,
    Named("sigma2_draws") = sigma2_draws,
    Named("burnin") = burnin,
    Named("thin") = thin
  );
}
