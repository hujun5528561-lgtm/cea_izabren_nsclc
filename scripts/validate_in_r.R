#!/usr/bin/env Rscript
# ==============================================================================
# Cross-Platform Statistical Validation Script (Python vs Gold-Standard R)
# Project: Cost-Effectiveness, VOI & Vial Optimization of Iza-bren vs Chemo
#          in EGFR-Mutated NSCLC (PANKU-Lung01, The Lancet, Oct 26, 2026)
#
# Validates three core statistical engines implemented in Python (psm_model.py &
# advanced_methods.py) against field gold-standard R packages per ISPOR-SMDM
# Good Research Practices (Eddy et al., Value in Health, 2012):
#   1. Parametric survival MLE (6 standard distributions) & Royston-Parmar
#      1-knot flexible spline (LogLik, AIC, BIC, 1y/2y/5y/10y survival, and
#      parameter estimates + Hessian SEs/covariance) -> flexsurv (v2.3+)
#   2. Unstratified Cox proportional-hazards back-validation (Breslow & Efron
#      ties, HR & 95% CI) -> survival::coxph
#   3. Non-parametric regression EVPPI cross-validation (GAM & MARS/Earth via
#      Heath/Strong/Jackson voi package + stratified mgcv::gam) -> voi & mgcv
#
# Outputs written to outputs/:
#   - r_cross_validation_survival.csv
#   - r_cross_validation_covariance.csv
#   - r_cross_validation_cox.csv
#   - r_cross_validation_evppi.csv
# ==============================================================================

suppressPackageStartupMessages({
  library(survival)
  library(flexsurv)
  library(mgcv)
  library(voi)
})

# Resolve project root cleanly whether invoked from root or scripts/
args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
if (length(file_arg) > 0) {
  script_path <- normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/")
  project_dir <- normalizePath(file.path(dirname(script_path), ".."), winslash = "/")
} else {
  project_dir <- normalizePath(getwd(), winslash = "/")
}

data_dir <- file.path(project_dir, "data")
out_dir  <- file.path(project_dir, "outputs")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("======================================================================\n")
cat("  R Cross-Platform Validation Suite (ISPOR-SMDM Software Validity)\n")
cat(sprintf("  R %s | survival %s | flexsurv %s | voi %s | mgcv %s\n",
            paste(R.version$major, R.version$minor, sep = "."),
            as.character(packageVersion("survival")),
            as.character(packageVersion("flexsurv")),
            as.character(packageVersion("voi")),
            as.character(packageVersion("mgcv"))))
cat("======================================================================\n\n")

# Optional auxiliary Python exports (MLE covariance & 10,000-draw VOI dataset)
scratch_dir <- Sys.getenv("CEA_SCRATCH_DIR", unset = "")
mle_cov_path <- if (nzchar(scratch_dir)) file.path(scratch_dir, "python_mle_cov.csv") else file.path(out_dir, "python_mle_cov.csv")
voi_draws_path <- if (nzchar(scratch_dir)) file.path(scratch_dir, "python_psa_voi_draws.csv") else file.path(out_dir, "python_psa_voi_draws.csv")

# ==============================================================================
# MODULE 1: Parametric Survival MLE (6 Standard) + Royston-Parmar 1-Knot Spline
# ==============================================================================
cat("[MODULE 1] Validating 7 survival distributions x 4 curves via flexsurv...\n")

py_surv <- read.csv(file.path(out_dir, "survival_fit_aic_bic.csv"), stringsAsFactors = FALSE)
py_cov_avail <- file.exists(mle_cov_path)
if (py_cov_avail) {
  py_cov_df <- read.csv(mle_cov_path, stringsAsFactors = FALSE)
}

curve_specs <- list(
  pfs_iza = "ipd_pfs_izabren.csv",
  pfs_che = "ipd_pfs_chemo.csv",
  os_iza  = "ipd_os_izabren.csv",
  os_che  = "ipd_os_chemo.csv"
)

# Map Python distribution names to flexsurv dist identifiers (exact parameterization match)
dist_map <- list(
  "Exponential"        = "exp",
  "Weibull"            = "weibullPH",
  "Gamma"              = "gamma",
  "Log-logistic"       = "llogis",
  "Log-normal"         = "lnorm",
  "Gompertz"           = "gompertz",
  "RP-Spline (1-knot)" = "rp1"
)

# Helper: extract R parameter vector & covariance transformed into Python's exact parameter coordinates
extract_aligned_params_cov <- function(fit, dist_label) {
  est_t <- fit$res.t[, "est"]
  cov_t <- as.matrix(fit$cov)
  pnames <- rownames(fit$res.t)
  dimnames(cov_t) <- list(pnames, pnames)
  names(est_t) <- pnames
  if (dist_label == "Exponential") {
    # Python: [log(lambda)], flexsurv exp: [log(rate)]
    p <- c(est_t["rate"])
    V <- matrix(cov_t["rate", "rate"], 1, 1)
  } else if (dist_label == "Weibull") {
    # Python: [log(lambda), log(gamma)] where S = exp(-lambda * t^gamma)
    # flexsurv weibullPH: S = exp(-scale * t^shape) -> res.t = [log(shape), log(scale)]
    idx <- c("scale", "shape")
    p <- est_t[idx]
    V <- cov_t[idx, idx, drop = FALSE]
  } else if (dist_label == "Gamma") {
    # Python: [log(shape), log(scale)], flexsurv gamma: [log(shape), log(rate)] with scale = 1/rate
    idx <- c("shape", "rate")
    p <- c(est_t["shape"], -est_t["rate"])
    J <- diag(c(1, -1))
    V <- J %*% cov_t[idx, idx, drop = FALSE] %*% t(J)
  } else if (dist_label == "Log-logistic") {
    # Python: [log(alpha=scale), log(beta=shape)], flexsurv llogis: [log(shape), log(scale)]
    idx <- c("scale", "shape")
    p <- est_t[idx]
    V <- cov_t[idx, idx, drop = FALSE]
  } else if (dist_label == "Log-normal") {
    # Python: [mu, log(sigma)], flexsurv lnorm: [meanlog, log(sdlog)]
    idx <- c("meanlog", "sdlog")
    p <- est_t[idx]
    V <- cov_t[idx, idx, drop = FALSE]
  } else if (dist_label == "Gompertz") {
    # Python: [log(lambda=rate), theta=shape], flexsurv gompertz: [shape, log(rate)]
    idx <- c("rate", "shape")
    p <- est_t[idx]
    V <- cov_t[idx, idx, drop = FALSE]
  } else if (dist_label == "RP-Spline (1-knot)") {
    # Python: [gamma0, gamma1, gamma2] on unorthogonalized log(t) hazard basis
    idx <- c("gamma0", "gamma1", "gamma2")
    p <- est_t[idx]
    V <- cov_t[idx, idx, drop = FALSE]
  }
  list(p = as.numeric(p), V = as.matrix(V))
}

surv_rows <- list()
cov_rows  <- list()
eval_times <- c(12, 24, 60, 120)

for (cname in names(curve_specs)) {
  ipd <- read.csv(file.path(data_dir, curve_specs[[cname]]))
  n_obs <- nrow(ipd)
  n_ev  <- sum(ipd$event > 0.5)

  for (dlabel in names(dist_map)) {
    fdist <- dist_map[[dlabel]]
    if (fdist == "rp1") {
      fit <- flexsurvspline(Surv(time_months, event) ~ 1, data = ipd, k = 1, scale = "hazard")
      k_p <- 3
    } else {
      fit <- flexsurvreg(Surv(time_months, event) ~ 1, data = ipd, dist = fdist)
      k_p <- fit$npars
    }

    r_ll  <- as.numeric(fit$loglik)
    r_aic <- as.numeric(fit$AIC)
    r_bic <- k_p * log(n_obs) - 2 * r_ll
    r_bic_d <- k_p * log(n_ev) - 2 * r_ll
    sm <- summary(fit, t = eval_times, type = "survival", ci = FALSE)[[1]]
    r_s <- setNames(sm$est, paste0("s", eval_times))

    # Match Python row
    py_row <- py_surv[py_surv$curve == cname & py_surv$distribution == dlabel, ]
    py_ll  <- py_row$LogLik[1]
    py_aic <- py_row$AIC[1]
    py_bic <- py_row$BIC[1]
    py_s12 <- py_row$Surv_12m[1]
    py_s24 <- py_row$Surv_24m[1]
    py_s60 <- py_row$Surv_60m[1]
    py_s120 <- py_row$Surv_120m[1]

    surv_rows[[length(surv_rows) + 1]] <- data.frame(
      Curve = cname,
      Distribution = dlabel,
      R_LogLik = round(r_ll, 4),
      Py_LogLik = py_ll,
      AbsDiff_LogLik = round(abs(r_ll - py_ll), 4),
      R_AIC = round(r_aic, 4),
      Py_AIC = py_aic,
      AbsDiff_AIC = round(abs(r_aic - py_aic), 4),
      R_Surv12m = round(r_s["s12"], 5),
      Py_Surv12m = py_s12,
      R_Surv24m = round(r_s["s24"], 5),
      Py_Surv24m = py_s24,
      R_Surv60m = round(r_s["s60"], 5),
      Py_Surv60m = py_s60,
      AbsDiff_Surv60m = round(abs(r_s["s60"] - py_s60), 5),
      R_Surv120m = round(r_s["s120"], 5),
      Py_Surv120m = py_s120,
      AbsDiff_Surv120m = round(abs(r_s["s120"] - py_s120), 5),
      stringsAsFactors = FALSE
    )

    if (py_cov_avail) {
      aligned <- extract_aligned_params_cov(fit, dlabel)
      r_p  <- aligned$p
      r_se <- sqrt(diag(aligned$V))
      pc   <- py_cov_df[py_cov_df$curve == cname & py_cov_df$distribution == dlabel, ]
      if (nrow(pc) == 1) {
        py_p  <- as.numeric(pc[1, paste0("p", 0:(k_p - 1))])
        py_se <- as.numeric(pc[1, paste0("se", 0:(k_p - 1))])
        max_p_diff <- max(abs(r_p - py_p))
        max_se_rel <- max(abs(r_se - py_se) / pmax(r_se, 1e-8)) * 100
        r_corr01 <- if (k_p >= 2) aligned$V[1, 2] / (r_se[1] * r_se[2]) else NA
        py_corr01 <- if (k_p >= 2) pc$cov01[1] / (py_se[1] * py_se[2]) else NA
        cov_rows[[length(cov_rows) + 1]] <- data.frame(
          Curve = cname,
          Distribution = dlabel,
          MaxAbsDiff_Param = round(max_p_diff, 6),
          MaxRelDiff_SE_Pct = round(max_se_rel, 4),
          R_Corr01 = round(r_corr01, 5),
          Py_Corr01 = round(py_corr01, 5),
          AbsDiff_Corr01 = round(abs(r_corr01 - py_corr01), 5),
          R_SE0 = round(r_se[1], 5),
          Py_SE0 = round(py_se[1], 5),
          R_SE1 = if (k_p >= 2) round(r_se[2], 5) else NA,
          Py_SE1 = if (k_p >= 2) round(py_se[2], 5) else NA,
          R_SE2 = if (k_p >= 3) round(r_se[3], 5) else NA,
          Py_SE2 = if (k_p >= 3) round(py_se[3], 5) else NA,
          stringsAsFactors = FALSE
        )
      }
    }
  }
}

surv_val_df <- do.call(rbind, surv_rows)
write.csv(surv_val_df, file.path(out_dir, "r_cross_validation_survival.csv"), row.names = FALSE)

cat(sprintf("  Completed %d curve-distribution fits.\n", nrow(surv_val_df)))
cat(sprintf("  Max |Delta LogLik| across all 28 fits (vs rounded 2-dp Py CSV): %.4f\n", max(surv_val_df$AbsDiff_LogLik)))
cat(sprintf("  Max |Delta AIC|    across all 28 fits (vs rounded 2-dp Py CSV): %.4f\n", max(surv_val_df$AbsDiff_AIC)))
cat(sprintf("  Max |Delta S(60m)| across all 28 fits (vs rounded 4-dp Py CSV): %.5f\n", max(surv_val_df$AbsDiff_Surv60m)))
cat(sprintf("  Max |Delta S(120m)|across all 28 fits (vs rounded 4-dp Py CSV): %.5f\n", max(surv_val_df$AbsDiff_Surv120m)))

if (length(cov_rows) > 0) {
  cov_val_df <- do.call(rbind, cov_rows)
  write.csv(cov_val_df, file.path(out_dir, "r_cross_validation_covariance.csv"), row.names = FALSE)
  cat(sprintf("  Max |Delta Param|  across all 28 fits (unrounded):             %.6f\n", max(cov_val_df$MaxAbsDiff_Param)))
  cat(sprintf("  Max RelDiff in SE  across all 28 fits:                         %.4f%%\n", max(cov_val_df$MaxRelDiff_SE_Pct)))
  cat(sprintf("  Max |Delta Corr01| across 2-3 param fits:                      %.5f\n", max(cov_val_df$AbsDiff_Corr01, na.rm = TRUE)))
}

# Print any discrepancy > 0.01 in LogLik or > 0.001 in survival for full transparency
flagged <- surv_val_df[surv_val_df$AbsDiff_LogLik > 0.01 | surv_val_df$AbsDiff_Surv60m > 0.001 | surv_val_df$AbsDiff_Surv120m > 0.001, ]
if (nrow(flagged) > 0) {
  cat("  [NOTE] Fits exceeding (0.01 LogLik or 0.001 Surv) threshold:\n")
  print(flagged[, c("Curve", "Distribution", "R_LogLik", "Py_LogLik", "AbsDiff_LogLik", "R_Surv60m", "Py_Surv60m", "AbsDiff_Surv60m")])
} else {
  cat("  [PASS] All 28 fits within <0.01 LogLik and <0.001 5y/10y survival!\n")
}
cat("\n")

# ==============================================================================
# MODULE 2: Unstratified Cox Proportional-Hazards Back-Validation
# ==============================================================================
cat("[MODULE 2] Validating Cox PH back-validation via survival::coxph...\n")

py_cox <- read.csv(file.path(out_dir, "ipd_cox_verification.csv"), stringsAsFactors = FALSE)

run_cox_pair <- function(ep_label, f_iza, f_che, py_hr, py_lo, py_hi) {
  d1 <- read.csv(file.path(data_dir, f_iza)); d1$arm <- 1
  d0 <- read.csv(file.path(data_dir, f_che)); d0$arm <- 0
  dd <- rbind(d1, d0)

  fit_b <- coxph(Surv(time_months, event) ~ arm, data = dd, ties = "breslow")
  fit_e <- coxph(Surv(time_months, event) ~ arm, data = dd, ties = "efron")
  sb <- summary(fit_b)$conf.int[1, c("exp(coef)", "lower .95", "upper .95")]
  se <- summary(fit_e)$conf.int[1, c("exp(coef)", "lower .95", "upper .95")]

  data.frame(
    Endpoint = ep_label,
    Py_Breslow_HR = py_hr,
    Py_95CI = sprintf("%.3f-%.3f", py_lo, py_hi),
    R_Breslow_HR = round(as.numeric(sb[1]), 4),
    R_Breslow_95CI = sprintf("%.4f-%.4f", sb[2], sb[3]),
    AbsDiff_Breslow_HR = round(abs(as.numeric(sb[1]) - py_hr), 4),
    R_Efron_HR = round(as.numeric(se[1]), 4),
    R_Efron_95CI = sprintf("%.4f-%.4f", se[2], se[3]),
    stringsAsFactors = FALSE
  )
}

cox_val_df <- rbind(
  run_cox_pair("BICR-PFS", "ipd_pfs_izabren.csv", "ipd_pfs_chemo.csv",
               py_cox$Reconstructed_Unstratified_HR[1],
               py_cox$Reconstructed_95CI_Low[1],
               py_cox$Reconstructed_95CI_High[1]),
  run_cox_pair("mITT OS",  "ipd_os_izabren.csv",  "ipd_os_chemo.csv",
               py_cox$Reconstructed_Unstratified_HR[2],
               py_cox$Reconstructed_95CI_Low[2],
               py_cox$Reconstructed_95CI_High[2])
)
write.csv(cox_val_df, file.path(out_dir, "r_cross_validation_cox.csv"), row.names = FALSE)
print(cox_val_df)
cat("\n")

# ==============================================================================
# MODULE 3: Non-Parametric EVPPI Cross-Validation via voi (GAM & Earth/MARS)
# ==============================================================================
cat("[MODULE 3] Validating EVPI & EVPPI via voi (GAM / Earth-MARS) + mgcv::gam...\n")

if (file.exists(voi_draws_path)) {
  df_v <- read.csv(voi_draws_path, stringsAsFactors = FALSE)
  py_evppi <- read.csv(file.path(out_dir, "innovation2_evppi_groups.csv"), stringsAsFactors = FALSE)

  inmb <- df_v$inmb_nrdl55
  # 2-option net benefit matrix for voi::evpi / voi::evppi:
  # Option 1 (Chemo reference) = 0, Option 2 (Iza-bren) = INMB
  nb_mat <- cbind(Chemo = rep(0, length(inmb)), Izabren = inmb)
  evpi_obj <- voi::evpi(nb_mat)
  r_evpi <- if (is.list(evpi_obj) && "evpi" %in% names(evpi_obj)) as.numeric(evpi_obj$evpi[1]) else as.numeric(evpi_obj[1])
  py_evpi <- py_evppi$Total_EVPI_PerPatient_CNY[1]
  cat(sprintf("  Exact EVPI check (NRDL -60%% @ 3x GDP): R voi::evpi = %.2f vs Python = %.2f (diff = %.4f)\n",
              r_evpi, py_evpi, abs(r_evpi - py_evpi)))

  # Helper: Stratified non-parametric EVPPI for model-specific raw survival MLE parameters
  # Fits mgcv::gam (thin-plate smooths with GCV/REML) and earth::earth (MARS) within each model stratum
  compute_stratified_r_evppi <- function(y, model_vec, p_mat, method = c("gam", "earth")) {
    method <- match.arg(method)
    g_hat <- numeric(length(y))
    models <- unique(model_vec)
    for (m in models) {
      idx <- which(model_vec == m)
      n_m <- length(idx)
      y_m <- y[idx]
      # Identify non-constant parameter columns for this model stratum
      Xm <- p_mat[idx, , drop = FALSE]
      keep_cols <- apply(Xm, 2, function(col) sd(col) > 1e-10)
      Xm <- Xm[, keep_cols, drop = FALSE]
      d_m <- ncol(Xm)

      if (n_m < 40 || d_m == 0) {
        # Leave-one-out conditional mean for tiny strata (zero in-sample upward bias)
        g_hat[idx] <- if (n_m > 1) (sum(y_m) - y_m) / (n_m - 1) else y_m
      } else if (method == "gam") {
        df_m <- as.data.frame(Xm)
        cnames <- paste0("x", seq_len(d_m))
        colnames(df_m) <- cnames
        df_m$y <- y_m
        # Use pairwise tensor-product / additive thin-plate splines (Strong-Oakley-Brennan GAM)
        k_basis <- if (n_m < 150) 4 else 6
        if (d_m == 2) {
          fml <- as.formula(sprintf("y ~ te(x1, x2, k=%d)", k_basis))
        } else if (d_m == 4 && n_m >= 250) {
          # Pairwise interactions within arm + across arms via smooth additive + 2D tensors
          fml <- as.formula(sprintf("y ~ s(x1, k=%d) + s(x2, k=%d) + s(x3, k=%d) + s(x4, k=%d) + ti(x1, x2, k=4) + ti(x3, x4, k=4) + ti(x1, x3, k=4)",
                                    k_basis, k_basis, k_basis, k_basis))
        } else {
          terms <- sprintf("s(%s, k=%d)", cnames, k_basis)
          fml <- as.formula(paste("y ~", paste(terms, collapse = " + ")))
        }
        fit_g <- tryCatch(
          mgcv::gam(fml, data = df_m, method = "REML"),
          error = function(e) lm(y ~ ., data = df_m)
        )
        g_hat[idx] <- as.numeric(fitted(fit_g))
      } else if (method == "earth") {
        # voi::evppi(method = "earth") uses earth::earth(degree = 2) with GCV pruning
        df_m <- as.data.frame(Xm)
        cnames <- paste0("x", seq_len(d_m))
        colnames(df_m) <- cnames
        fit_e <- earth::earth(x = df_m, y = y_m, degree = 2)
        g_hat[idx] <- as.numeric(predict(fit_e, newdata = df_m))
      }
    }
    max(mean(pmax(0, g_hat)) - max(0, mean(g_hat)), 0)
  }

  # 1) Continuous groups directly via voi::evppi(method = "gam") and voi::evppi(method = "earth")
  cost_cols <- if ("subsequent_cost_multiplier_iza" %in% colnames(df_v) && "subsequent_cost_multiplier" %in% colnames(df_v)) {
    c("subsequent_cost_multiplier", "subsequent_cost_multiplier_iza", "subsequent_cost_multiplier_che", "gcsf_primary_cost_per_cycle", "prop_gcsf_primary_iza", "pemetrexed_price_per_500mg", "ae_cost_multiplier")
  } else if ("subsequent_cost_multiplier_iza" %in% colnames(df_v)) {
    c("subsequent_cost_multiplier_iza", "subsequent_cost_multiplier_che", "gcsf_primary_cost_per_cycle", "prop_gcsf_primary_iza", "pemetrexed_price_per_500mg", "ae_cost_multiplier")
  } else {
    c("subsequent_cost_multiplier", "gcsf_primary_cost_per_cycle", "prop_gcsf_primary_iza", "pemetrexed_price_per_500mg", "ae_cost_multiplier")
  }
  cont_groups <- list(
    "Health State Utilities (PFS, PD & AE Disutility)" = c("u_pfs", "u_pd", "ae_disutility_multiplier"),
    "Body Weight & Relative Dose Intensity (RDI)" = c("patient_weight_kg", "izabren_rdi", "patient_bsa_m2"),
    "Non-Iza-bren Costs (Subsequent, G-CSF, Chemo, AE)" = cost_cols
  )

  evppi_rows <- list()

  # OS stratified group
  os_pmat <- as.matrix(df_v[, c("os_p0", "os_p1", "os_p2", "os_p3", "os_p4", "os_p5")])
  r_os_gam   <- min(compute_stratified_r_evppi(inmb, df_v$os_model, os_pmat, "gam"), r_evpi)
  r_os_earth <- min(compute_stratified_r_evppi(inmb, df_v$os_model, os_pmat, "earth"), r_evpi)
  py_os <- py_evppi[grepl("^OS Survival", py_evppi$Parameter_Group), ]
  evppi_rows[[length(evppi_rows) + 1]] <- data.frame(
    Parameter_Group = py_os$Parameter_Group[1],
    Py_5FoldCV_Poly_CNY = py_os$EVPPI_PerPatient_CNY[1],
    Py_Share_Pct = py_os$Share_of_Total_EVPI_Pct[1],
    R_GAM_CNY = round(r_os_gam, 2),
    R_GAM_Share_Pct = round(r_os_gam / r_evpi * 100, 1),
    R_Earth_MARS_CNY = round(r_os_earth, 2),
    R_Earth_Share_Pct = round(r_os_earth / r_evpi * 100, 1),
    R_Method = "Stratified mgcv::gam (REML) & earth (MARS deg=2)",
    stringsAsFactors = FALSE
  )

  # PFS stratified group
  pfs_pmat <- as.matrix(df_v[, c("pfs_p0", "pfs_p1", "pfs_p2", "pfs_p3", "pfs_p4", "pfs_p5")])
  r_pfs_gam   <- min(compute_stratified_r_evppi(inmb, df_v$pfs_model, pfs_pmat, "gam"), r_evpi)
  r_pfs_earth <- min(compute_stratified_r_evppi(inmb, df_v$pfs_model, pfs_pmat, "earth"), r_evpi)
  py_pfs <- py_evppi[grepl("^PFS Survival", py_evppi$Parameter_Group), ]
  evppi_rows[[length(evppi_rows) + 1]] <- data.frame(
    Parameter_Group = py_pfs$Parameter_Group[1],
    Py_5FoldCV_Poly_CNY = py_pfs$EVPPI_PerPatient_CNY[1],
    Py_Share_Pct = py_pfs$Share_of_Total_EVPI_Pct[1],
    R_GAM_CNY = round(r_pfs_gam, 2),
    R_GAM_Share_Pct = round(r_pfs_gam / r_evpi * 100, 1),
    R_Earth_MARS_CNY = round(r_pfs_earth, 2),
    R_Earth_Share_Pct = round(r_pfs_earth / r_evpi * 100, 1),
    R_Method = "Stratified mgcv::gam (REML) & earth (MARS deg=2)",
    stringsAsFactors = FALSE
  )

  # Continuous parameter groups via official voi::evppi()
  for (gname in names(cont_groups)) {
    cols <- cont_groups[[gname]]
    inp_df <- df_v[, cols, drop = FALSE]
    # Note: voi::evppi(method="gam") handles up to 4 inputs via te(), for 5 inputs use gam_formula with additive s()
    res_gam <- tryCatch({
      if (length(cols) <= 4) {
        as.numeric(voi::evppi(outputs = nb_mat, inputs = inp_df, pars = cols, method = "gam")$evppi)
      } else {
        gf <- paste(sprintf("s(%s)", cols), collapse = " + ")
        as.numeric(voi::evppi(outputs = nb_mat, inputs = inp_df, pars = cols, method = "gam", gam_formula = gf)$evppi)
      }
    }, error = function(e) {
      cat(sprintf("    [WARN] voi::evppi GAM fallback for %s: %s\n", gname, e$message))
      NA_real_
    })
    res_earth <- tryCatch(
      as.numeric(voi::evppi(outputs = nb_mat, inputs = inp_df, pars = cols, method = "earth")$evppi),
      error = function(e) NA_real_
    )

    py_g <- py_evppi[py_evppi$Parameter_Group == gname, ]
    evppi_rows[[length(evppi_rows) + 1]] <- data.frame(
      Parameter_Group = gname,
      Py_5FoldCV_Poly_CNY = py_g$EVPPI_PerPatient_CNY[1],
      Py_Share_Pct = py_g$Share_of_Total_EVPI_Pct[1],
      R_GAM_CNY = round(min(res_gam, r_evpi), 2),
      R_GAM_Share_Pct = round(min(res_gam, r_evpi) / r_evpi * 100, 1),
      R_Earth_MARS_CNY = round(min(res_earth, r_evpi), 2),
      R_Earth_Share_Pct = round(min(res_earth, r_evpi) / r_evpi * 100, 1),
      R_Method = "voi::evppi (method='gam' & method='earth')",
      stringsAsFactors = FALSE
    )
  }

  evppi_val_df <- do.call(rbind, evppi_rows)
  evppi_val_df <- evppi_val_df[order(-evppi_val_df$R_GAM_CNY), ]
  write.csv(evppi_val_df, file.path(out_dir, "r_cross_validation_evppi.csv"), row.names = FALSE)
  print(evppi_val_df[, c("Parameter_Group", "Py_5FoldCV_Poly_CNY", "Py_Share_Pct",
                         "R_GAM_CNY", "R_GAM_Share_Pct", "R_Earth_MARS_CNY", "R_Earth_Share_Pct")])

  # Primary 2x GDP (-75% anchor) R cross-validation of all 5 EVPPI groups & Final-260 OS EVSI via voi / mgcv::gam / earth
  if (all(c("inmb_nrdl75_2x", "evsi_lri_114", "evsi_lrc_114") %in% colnames(df_v))) {
    inmb2x <- df_v$inmb_nrdl75_2x
    nb2x <- cbind(Chemo = rep(0, length(inmb2x)), Izabren = inmb2x)
    evpi2_obj <- voi::evpi(nb2x)
    r_evpi_2x <- if (is.list(evpi2_obj) && "evpi" %in% names(evpi2_obj)) as.numeric(evpi2_obj$evpi[1]) else as.numeric(evpi2_obj[1])
    py_2x_df <- read.csv(file.path(out_dir, "innovation2_evppi_groups_2x_primary.csv"), stringsAsFactors = FALSE)

    evppi_2x_rows <- list()

    # OS stratified group (2x GDP)
    r_os_2x_gam   <- min(compute_stratified_r_evppi(inmb2x, df_v$os_model, os_pmat, "gam"), r_evpi_2x)
    r_os_2x_earth <- min(compute_stratified_r_evppi(inmb2x, df_v$os_model, os_pmat, "earth"), r_evpi_2x)
    py_2x_os <- py_2x_df[grepl("^OS Survival", py_2x_df$Parameter_Group), ]
    evppi_2x_rows[[length(evppi_2x_rows) + 1]] <- data.frame(
      Parameter_Group = py_2x_os$Parameter_Group[1],
      Py_5FoldCV_Poly_CNY = py_2x_os$EVPPI_PerPatient_CNY[1],
      Py_Share_Pct = py_2x_os$Share_of_Total_EVPI_Pct[1],
      R_GAM_CNY = round(r_os_2x_gam, 2),
      R_GAM_Share_Pct = round(r_os_2x_gam / r_evpi_2x * 100, 1),
      R_Earth_MARS_CNY = round(r_os_2x_earth, 2),
      R_Earth_Share_Pct = round(r_os_2x_earth / r_evpi_2x * 100, 1),
      R_Method = "Stratified mgcv::gam (REML) & earth (MARS deg=2)",
      stringsAsFactors = FALSE
    )

    # PFS stratified group (2x GDP)
    r_pfs_2x_gam   <- min(compute_stratified_r_evppi(inmb2x, df_v$pfs_model, pfs_pmat, "gam"), r_evpi_2x)
    r_pfs_2x_earth <- min(compute_stratified_r_evppi(inmb2x, df_v$pfs_model, pfs_pmat, "earth"), r_evpi_2x)
    py_2x_pfs <- py_2x_df[grepl("^PFS Survival", py_2x_df$Parameter_Group), ]
    evppi_2x_rows[[length(evppi_2x_rows) + 1]] <- data.frame(
      Parameter_Group = py_2x_pfs$Parameter_Group[1],
      Py_5FoldCV_Poly_CNY = py_2x_pfs$EVPPI_PerPatient_CNY[1],
      Py_Share_Pct = py_2x_pfs$Share_of_Total_EVPI_Pct[1],
      R_GAM_CNY = round(r_pfs_2x_gam, 2),
      R_GAM_Share_Pct = round(r_pfs_2x_gam / r_evpi_2x * 100, 1),
      R_Earth_MARS_CNY = round(r_pfs_2x_earth, 2),
      R_Earth_Share_Pct = round(r_pfs_2x_earth / r_evpi_2x * 100, 1),
      R_Method = "Stratified mgcv::gam (REML) & earth (MARS deg=2)",
      stringsAsFactors = FALSE
    )

    # Continuous groups (2x GDP) via official voi::evppi()
    for (gname in names(cont_groups)) {
      cols <- cont_groups[[gname]]
      inp_df <- df_v[, cols, drop = FALSE]
      res_gam_2x <- tryCatch({
        if (length(cols) <= 4) {
          as.numeric(voi::evppi(outputs = nb2x, inputs = inp_df, pars = cols, method = "gam")$evppi)
        } else {
          gf <- paste(sprintf("s(%s)", cols), collapse = " + ")
          as.numeric(voi::evppi(outputs = nb2x, inputs = inp_df, pars = cols, method = "gam", gam_formula = gf)$evppi)
        }
      }, error = function(e) {
        cat(sprintf("    [WARN] voi::evppi 2x GAM fallback for %s: %s\n", gname, e$message))
        NA_real_
      })
      res_earth_2x <- tryCatch(
        as.numeric(voi::evppi(outputs = nb2x, inputs = inp_df, pars = cols, method = "earth")$evppi),
        error = function(e) NA_real_
      )
      py_2x_g <- py_2x_df[py_2x_df$Parameter_Group == gname, ]
      evppi_2x_rows[[length(evppi_2x_rows) + 1]] <- data.frame(
        Parameter_Group = gname,
        Py_5FoldCV_Poly_CNY = py_2x_g$EVPPI_PerPatient_CNY[1],
        Py_Share_Pct = py_2x_g$Share_of_Total_EVPI_Pct[1],
        R_GAM_CNY = round(min(res_gam_2x, r_evpi_2x), 2),
        R_GAM_Share_Pct = round(min(res_gam_2x, r_evpi_2x) / r_evpi_2x * 100, 1),
        R_Earth_MARS_CNY = round(min(res_earth_2x, r_evpi_2x), 2),
        R_Earth_Share_Pct = round(min(res_earth_2x, r_evpi_2x) / r_evpi_2x * 100, 1),
        R_Method = "voi::evppi (method='gam' & method='earth')",
        stringsAsFactors = FALSE
      )
    }

    evppi_2x_val_df <- do.call(rbind, evppi_2x_rows)
    evppi_2x_val_df <- evppi_2x_val_df[order(-evppi_2x_val_df$R_GAM_CNY), ]
    write.csv(evppi_2x_val_df, file.path(out_dir, "r_cross_validation_evppi_2x.csv"), row.names = FALSE)
    cat("\n  [2x GDP -78% Primary 5-Group EVPPI Check]\n")
    print(evppi_2x_val_df[, c("Parameter_Group", "Py_5FoldCV_Poly_CNY", "Py_Share_Pct",
                              "R_GAM_CNY", "R_GAM_Share_Pct", "R_Earth_MARS_CNY", "R_Earth_Share_Pct")])

    df_evsi <- data.frame(y = inmb2x, lri = df_v$evsi_lri_114, lrc = df_v$evsi_lrc_114)
    fit_evsi_gam <- mgcv::gam(y ~ s(lri, k = 8) + s(lrc, k = 8) + ti(lri, lrc, k = 4), data = df_evsi, method = "REML")
    g_evsi <- as.numeric(fitted(fit_evsi_gam))
    r_evsi_260_gam <- max(mean(pmax(0, g_evsi)) - max(0, mean(g_evsi)), 0)
    set.seed(2026)
    evsi_folds <- sample(rep(1:5, length.out = nrow(df_evsi)))
    g_evsi_oof <- numeric(nrow(df_evsi))
    for (fk in 1:5) {
      f_k <- mgcv::gam(y ~ s(lri, k = 8) + s(lrc, k = 8) + ti(lri, lrc, k = 4),
                       data = df_evsi[evsi_folds != fk, ], method = "REML")
      g_evsi_oof[evsi_folds == fk] <- as.numeric(predict(f_k, newdata = df_evsi[evsi_folds == fk, ]))
    }
    r_evsi_260_gam_oof <- max(mean(pmax(0, g_evsi_oof)) - max(0, mean(g_evsi_oof)), 0)
    py_evsi <- read.csv(file.path(out_dir, "innovation2_evsi_final_os.csv"), stringsAsFactors = FALSE)
    py_260 <- py_evsi[grepl("2x GDP", py_evsi$Decision_Boundary) & py_evsi$Additional_OS_Events == 114, ]
    cat(sprintf("\n  [2x GDP -78%% Primary Check] EVPI: R=%.2f vs Py=%.2f | OS EVPPI: R GAM=%.2f (%.1f%%) vs Py=%.2f (%.1f%%)\n",
                r_evpi_2x, py_2x_os$Total_EVPI_PerPatient_CNY[1],
                r_os_2x_gam, r_os_2x_gam / r_evpi_2x * 100,
                py_2x_os$EVPPI_PerPatient_CNY[1], py_2x_os$Share_of_Total_EVPI_Pct[1]))
    if (nrow(py_260) >= 1) {
      cat(sprintf("  [Final-260 (+114) EVSI Check] R mgcv::gam (5-fold OOF)=%.2f (in-sample=%.2f) vs Py 5-fold Spline=%.2f (OOF diff=%.2f)\n",
                  r_evsi_260_gam_oof, r_evsi_260_gam, py_260$EVSI_PerPatient_CNY[1], abs(r_evsi_260_gam_oof - py_260$EVSI_PerPatient_CNY[1])))
    }
    evsi_r_df <- data.frame(
      Metric = c("Primary_2x_EVPI", "Primary_2x_OS_EVPPI", "Primary_2x_Final260_OS_EVSI_InSample", "Primary_2x_Final260_OS_EVSI_5FoldOOF"),
      R_GAM_CNY = round(c(r_evpi_2x, r_os_2x_gam, r_evsi_260_gam, r_evsi_260_gam_oof), 2),
      Py_CNY = round(c(py_2x_os$Total_EVPI_PerPatient_CNY[1], py_2x_os$EVPPI_PerPatient_CNY[1],
                       if (nrow(py_260) >= 1) py_260$EVSI_PerPatient_CNY[1] else NA_real_,
                       if (nrow(py_260) >= 1) py_260$EVSI_PerPatient_CNY[1] else NA_real_), 2),
      stringsAsFactors = FALSE
    )
    write.csv(evsi_r_df, file.path(out_dir, "r_cross_validation_2x_evsi.csv"), row.names = FALSE)
  }
} else {
  cat("  [SKIP] VOI draws file not found at:", voi_draws_path, "\n")
}

cat("\n======================================================================\n")
cat("  All R cross-platform validation outputs written to outputs/\n")
cat("======================================================================\n")
