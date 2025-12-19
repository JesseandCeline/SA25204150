#include <Rcpp.h>
using namespace Rcpp;

// [[Rcpp::export]]
Rcpp::List mh_custom_cpp(Rcpp::Function log_target,
                         Rcpp::Function rproposal,
                         Rcpp::Nullable<Rcpp::Function> dproposal,
                         Rcpp::NumericVector x0,
                         int n_iter,
                         SEXP data,
                         int burnin,
                         int thin) {

  Rcpp::RNGScope scope;

  if (n_iter <= 1) stop("n_iter must be > 1");
  if (burnin < 0) stop("burnin must be >= 0");
  if (thin < 1) stop("thin must be >= 1");

  int d = x0.size();
  if (d < 1) stop("x0 must be non-empty.");

  bool has_data = !Rf_isNull(data);
  Rcpp::RObject data_obj(data);

  auto eval_logpi = [&](const Rcpp::NumericVector& x)->double {
    if (has_data) return Rcpp::as<double>(log_target(x, data_obj));
    return Rcpp::as<double>(log_target(x));
  };

  auto eval_logq = [&](const Rcpp::NumericVector& y,
                       const Rcpp::NumericVector& x)->double {
                         if (dproposal.isNull()) return 0.0; // assume symmetric
                         Rcpp::Function dprop(dproposal.get()); // 只在这里构造
                         if (has_data) return Rcpp::as<double>(dprop(y, x, data_obj));
                         return Rcpp::as<double>(dprop(y, x));
                       };

  Rcpp::NumericMatrix chain(n_iter, d);
  for (int j = 0; j < d; ++j) chain(0, j) = x0[j];

  Rcpp::NumericVector x_curr = Rcpp::clone(x0);
  double logp = eval_logpi(x_curr);
  int n_accept = 0;

  for (int it = 1; it < n_iter; ++it) {
    Rcpp::NumericVector y = has_data ?
    Rcpp::as<Rcpp::NumericVector>(rproposal(x_curr, data_obj)) :
    Rcpp::as<Rcpp::NumericVector>(rproposal(x_curr));

    if (y.size() != d) stop("rproposal must return a vector of same length as x0.");

    double logp_y = eval_logpi(y);

    double log_alpha = (logp_y - logp);
    if (!dproposal.isNull()) {
      log_alpha += eval_logq(x_curr, y) - eval_logq(y, x_curr);
    }

    if (std::log(R::runif(0.0, 1.0)) < log_alpha) {
      x_curr = y;
      logp = logp_y;
      n_accept++;
    }

    for (int j = 0; j < d; ++j) chain(it, j) = x_curr[j];
  }

  int start = std::min(burnin, n_iter - 1);
  int kept = 0;
  for (int i = start; i < n_iter; i += thin) kept++;

  Rcpp::NumericMatrix draws(kept, d);
  int k = 0;
  for (int i = start; i < n_iter; i += thin) {
    for (int j = 0; j < d; ++j) draws(k, j) = chain(i, j);
    k++;
  }

  return Rcpp::List::create(
    _["draws"] = draws,
    _["accept_rate"] = (double)n_accept / (double)(n_iter - 1),
    _["n_accept"] = n_accept,
    _["kernel"] = "custom"
  );
}
