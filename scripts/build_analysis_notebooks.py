from __future__ import annotations

from pathlib import Path
import textwrap

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def make_notebook(cells, kernel_name: str, display_name: str, language: str):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {
        "display_name": display_name,
        "language": language,
        "name": kernel_name,
    }
    nb.metadata.language_info = {"name": language}
    return nb


def tier1_notebook():
    return make_notebook(
        [
            md(
                """
                # Tier 1 Econometric Baseline

                This notebook is exploratory. The current export is small and perfectly confounded on stage, market order, scenario, and true probability, so every table below is descriptive or association-based only. Inequality is summarized as the change in market Gini from endowments to final balances, with rank-based tests used for inference.
                """
            ),
            code(
                """
                suppressPackageStartupMessages({
                  library(readr)
                  library(dplyr)
                  library(tidyr)
                  library(ggplot2)
                  library(fixest)
                  library(broom)
                  library(boot)
                  library(purrr)
                })

                root_dir <- if (dir.exists(file.path("..", "results", "cache", "panels"))) ".." else "."
                cache_dir <- file.path(root_dir, "results", "cache", "panels")
                table_dir <- file.path(root_dir, "results", "tables", "tier1")
                fig_dir <- file.path(root_dir, "results", "figures", "tier1")
                dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
                dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
                stopifnot(dir.exists(cache_dir))

                market_panel <- read_csv(file.path(cache_dir, "market_panel.csv"), show_col_types = FALSE)
                round_panel <- read_csv(file.path(cache_dir, "round_panel.csv"), show_col_types = FALSE)
                trader_panel <- read_csv(file.path(cache_dir, "trader_panel.csv"), show_col_types = FALSE)
                crra_panel <- read_csv(file.path(cache_dir, "crra_panel.csv"), show_col_types = FALSE)
                trade_panel <- read_csv(file.path(cache_dir, "trade_panel.csv"), show_col_types = FALSE)

                gini <- function(x) {
                  x <- sort(as.numeric(x[!is.na(x)]))
                  n <- length(x)
                  if (n == 0 || sum(x) == 0) return(NA_real_)
                  (2 * sum(x * seq_len(n))) / (n * sum(x)) - (n + 1) / n
                }

                safe_write_plot <- function(plot, file, width = 7, height = 4) {
                  ggsave(filename = file, plot = plot, width = width, height = height, dpi = 150)
                }
                """
            ),
            code(
                """
                sample_audit <- tibble(
                  panel = c("market_panel", "round_panel", "trader_panel", "crra_panel", "trade_panel"),
                  rows = c(nrow(market_panel), nrow(round_panel), nrow(trader_panel), nrow(crra_panel), nrow(trade_panel)),
                  columns = c(ncol(market_panel), ncol(round_panel), ncol(trader_panel), ncol(crra_panel), ncol(trade_panel)),
                  sessions = c(n_distinct(market_panel$session_id), n_distinct(round_panel$session_id), n_distinct(trader_panel$session_id), n_distinct(crra_panel$session_id), n_distinct(trade_panel$session_id))
                )
                write_csv(sample_audit, file.path(table_dir, "sample_audit.csv"))

                design_confounds <- market_panel %>%
                  group_by(stage) %>%
                  summarise(
                    scenario_ids = paste(sort(unique(scenario_id)), collapse = ","),
                    market_numbers = paste(sort(unique(market_number)), collapse = ","),
                    true_probabilities = paste(sort(unique(true_probability)), collapse = ","),
                    .groups = "drop"
                  ) %>%
                  mutate(
                    stage_scenario_perfect = !grepl(",", scenario_ids),
                    stage_market_order_perfect = !grepl(",", market_numbers),
                    stage_true_probability_perfect = !grepl(",", true_probabilities)
                  )
                write_csv(design_confounds, file.path(table_dir, "design_confounds.csv"))

                sample_plot <- ggplot(sample_audit, aes(panel, rows, fill = panel)) +
                  geom_col(show.legend = FALSE) +
                  coord_flip() +
                  labs(title = "Canonical panel row counts", x = NULL, y = "Rows")
                safe_write_plot(sample_plot, file.path(fig_dir, "sample_audit.png"))

                confound_plot <- design_confounds %>%
                  pivot_longer(cols = starts_with("stage_"), names_to = "dimension", values_to = "perfect") %>%
                  ggplot(aes(stage, dimension, fill = perfect)) +
                  geom_tile(color = "white") +
                  scale_fill_manual(values = c(`TRUE` = "#2c7fb8", `FALSE` = "#fdae61")) +
                  labs(title = "Observed design confounding", x = "Stage", y = NULL, fill = "Perfect")
                safe_write_plot(confound_plot, file.path(fig_dir, "design_confounds.png"))

                print(sample_audit)
                print(design_confounds)
                """
            ),
            code(
                """
                efficiency_by_stage <- round_panel %>%
                  group_by(stage) %>%
                  summarise(
                    rounds = n(),
                    mean_abs_deviation = mean(abs_deviation_benchmark, na.rm = TRUE),
                    mean_round_improvement = mean(round_improvement_index, na.rm = TRUE),
                    mean_round_volume = mean(round_volume, na.rm = TRUE),
                    mean_trade_count = mean(trade_count, na.rm = TRUE),
                    .groups = "drop"
                  )
                write_csv(efficiency_by_stage, file.path(table_dir, "efficiency_by_stage.csv"))

                convergence_by_market <- round_panel %>%
                  group_by(session_id, market_id, stage, market_number) %>%
                  summarise(
                    final_gap = last(abs_deviation_benchmark),
                    mean_gap = mean(abs_deviation_benchmark, na.rm = TRUE),
                    convergence_round = if (any(abs_deviation_benchmark <= 0.05, na.rm = TRUE)) min(round_number[abs_deviation_benchmark <= 0.05], na.rm = TRUE) else NA_integer_,
                    .groups = "drop"
                  )
                write_csv(convergence_by_market, file.path(table_dir, "convergence_by_market.csv"))

                eff_plot <- ggplot(efficiency_by_stage, aes(factor(stage), mean_abs_deviation, group = 1)) +
                  geom_col(fill = "#4c78a8") +
                  labs(title = "Mean round mispricing by stage", x = "Stage", y = "Mean abs deviation")
                safe_write_plot(eff_plot, file.path(fig_dir, "efficiency_by_stage.png"))

                conv_plot <- ggplot(convergence_by_market, aes(factor(market_number), final_gap, color = factor(stage))) +
                  geom_point(size = 2) +
                  labs(title = "Final gap by market", x = "Market number", y = "Final abs deviation", color = "Stage")
                safe_write_plot(conv_plot, file.path(fig_dir, "convergence_by_market.png"))
                """
            ),
            code(
                """
                stage_association_model <- feols(
                  abs_deviation_benchmark ~ i(stage, ref = 1) + trade_count + round_volume | session_id + round_number,
                  data = round_panel
                )
                stage_association_regression <- tidy(stage_association_model, conf.int = TRUE)
                write_csv(stage_association_regression, file.path(table_dir, "stage_association_regression.csv"))

                leave_one_session_out <- map_dfr(sort(unique(round_panel$session_id)), function(left_out) {
                  fit <- feols(
                    abs_deviation_benchmark ~ i(stage, ref = 1) + trade_count | round_number,
                    data = filter(round_panel, session_id != left_out)
                  )
                  tidy(fit, conf.int = TRUE) %>%
                    mutate(left_out_session = left_out)
                })
                write_csv(leave_one_session_out, file.path(table_dir, "leave_one_session_out.csv"))

                regression_plot <- stage_association_regression %>%
                  filter(grepl("stage", term)) %>%
                  ggplot(aes(term, estimate)) +
                  geom_col(fill = "#f58518") +
                  coord_flip() +
                  labs(title = "Adjusted stage association coefficients", x = NULL, y = "Estimate")
                safe_write_plot(regression_plot, file.path(fig_dir, "stage_association_regression.png"))
                """
            ),
            code(
                """
                error_decomposition <- round_panel %>%
                  select(session_id, market_id, round_id, stage, round_number, total_error_signed, aggregation_error_signed, signal_error_signed, round_improvement_index, rei) %>%
                  mutate(decomposition_gap = total_error_signed - aggregation_error_signed - signal_error_signed)
                write_csv(error_decomposition, file.path(table_dir, "error_decomposition.csv"))

                posterior_consensus_diagnostics <- round_panel %>%
                  group_by(stage) %>%
                  summarise(
                    mean_consensus_equal = mean(posterior_consensus_equal, na.rm = TRUE),
                    mean_consensus_endowment = mean(posterior_consensus_endowment, na.rm = TRUE),
                    mean_closing_price = mean(closing_price, na.rm = TRUE),
                    mean_true_probability = mean(true_probability, na.rm = TRUE),
                    mean_gap_equal = mean(closing_price - posterior_consensus_equal, na.rm = TRUE),
                    mean_gap_endowment = mean(closing_price - posterior_consensus_endowment, na.rm = TRUE),
                    .groups = "drop"
                  )
                write_csv(posterior_consensus_diagnostics, file.path(table_dir, "posterior_consensus_diagnostics.csv"))

                consensus_plot <- ggplot(round_panel, aes(posterior_consensus_equal, closing_price, color = factor(stage))) +
                  geom_point(alpha = 0.75) +
                  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
                  labs(title = "Posterior consensus vs closing price", x = "Consensus equal", y = "Closing price", color = "Stage")
                safe_write_plot(consensus_plot, file.path(fig_dir, "posterior_consensus_diagnostics.png"))
                """
            ),
            code(
                """
                participant_returns <- crra_panel %>%
                  group_by(session_id, participant_id) %>%
                  summarise(
                    mean_return_ratio = mean(return_ratio, na.rm = TRUE),
                    mean_final_balance = mean(final_balance, na.rm = TRUE),
                    risk_switch = first(switch_point),
                    risk_monotone = first(risk_monotone),
                    .groups = "drop"
                  )

                return_distributions <- crra_panel %>%
                  group_by(stage, role_tier) %>%
                  summarise(
                    n = n(),
                    mean_return_ratio = mean(return_ratio, na.rm = TRUE),
                    median_return_ratio = median(return_ratio, na.rm = TRUE),
                    sd_return_ratio = sd(return_ratio, na.rm = TRUE),
                    .groups = "drop"
                  )
                write_csv(return_distributions, file.path(table_dir, "return_distributions.csv"))

                market_gini_summary <- crra_panel %>%
                  group_by(session_id, market_id, stage, market_number) %>%
                  summarise(
                    n_participants = n_distinct(participant_id),
                    gini_start = gini(endowment_tokens),
                    gini_end = gini(final_balance),
                    gini_change = gini_end - gini_start,
                    .groups = "drop"
                  )
                write_csv(market_gini_summary, file.path(table_dir, "gini_market_summary.csv"))

                gini_paired_test <- wilcox.test(
                  market_gini_summary$gini_end,
                  market_gini_summary$gini_start,
                  paired = TRUE,
                  exact = FALSE
                )
                gini_sign_test <- binom.test(
                  sum(market_gini_summary$gini_change > 0, na.rm = TRUE),
                  sum(!is.na(market_gini_summary$gini_change) & market_gini_summary$gini_change != 0)
                )
                gini_stage_kw <- kruskal.test(gini_change ~ factor(stage), data = market_gini_summary)

                stage_pairs <- combn(sort(unique(market_gini_summary$stage)), 2, simplify = FALSE)
                gini_pairwise_stage_tests <- map_dfr(stage_pairs, function(pair) {
                  pair_data <- market_gini_summary %>% filter(stage %in% pair)
                  pair_test <- wilcox.test(gini_change ~ factor(stage), data = pair_data, exact = FALSE)
                  tibble(
                    test = "wilcoxon_rank_sum",
                    comparison = paste0("stage_", pair[1], "_vs_stage_", pair[2]),
                    stage_a = pair[1],
                    stage_b = pair[2],
                    statistic = unname(pair_test$statistic),
                    p_value = pair_test$p.value,
                    p_value_adjusted = NA_real_,
                    n = nrow(pair_data)
                  )
                }) %>%
                  mutate(p_value_adjusted = p.adjust(p_value, method = "BH"))

                gini_nonparametric_tests <- bind_rows(
                  tibble(
                    test = "wilcoxon_signed_rank",
                    comparison = "gini_end_vs_gini_start",
                    stage_a = NA_integer_,
                    stage_b = NA_integer_,
                    statistic = unname(gini_paired_test$statistic),
                    p_value = gini_paired_test$p.value,
                    p_value_adjusted = gini_paired_test$p.value,
                    n = nrow(market_gini_summary)
                  ),
                  tibble(
                    test = "sign_test",
                    comparison = "gini_change_positive_vs_nonzero",
                    stage_a = NA_integer_,
                    stage_b = NA_integer_,
                    statistic = unname(gini_sign_test$statistic),
                    p_value = gini_sign_test$p.value,
                    p_value_adjusted = gini_sign_test$p.value,
                    n = sum(!is.na(market_gini_summary$gini_change) & market_gini_summary$gini_change != 0)
                  ),
                  tibble(
                    test = "kruskal_wallis",
                    comparison = "gini_change_by_stage",
                    stage_a = NA_integer_,
                    stage_b = NA_integer_,
                    statistic = unname(gini_stage_kw$statistic),
                    p_value = gini_stage_kw$p.value,
                    p_value_adjusted = gini_stage_kw$p.value,
                    n = nrow(market_gini_summary)
                  )
                ) %>%
                  bind_rows(gini_pairwise_stage_tests)
                write_csv(gini_nonparametric_tests, file.path(table_dir, "gini_nonparametric_tests.csv"))

                set.seed(42)
                bootstrap_means <- replicate(200, {
                  sampled_participants <- sample(unique(participant_returns$participant_id), replace = TRUE)
                  resampled <- map_dfr(sampled_participants, function(pid) filter(participant_returns, participant_id == pid))
                  c(
                    mean_return_ratio = mean(resampled$mean_return_ratio, na.rm = TRUE),
                    mean_final_balance = mean(resampled$mean_final_balance, na.rm = TRUE)
                  )
                })
                bootstrap_means <- as.data.frame(t(bootstrap_means))
                return_bootstrap_intervals <- tibble(
                  metric = names(bootstrap_means),
                  lower = apply(bootstrap_means, 2, quantile, probs = 0.025, na.rm = TRUE),
                  upper = apply(bootstrap_means, 2, quantile, probs = 0.975, na.rm = TRUE)
                )
                write_csv(return_bootstrap_intervals, file.path(table_dir, "return_bootstrap_intervals.csv"))

                return_plot <- ggplot(crra_panel, aes(factor(stage), return_ratio, fill = role_tier)) +
                  geom_boxplot(outlier.alpha = 0.35) +
                  labs(title = "Return distributions by stage and role tier", x = "Stage", y = "Return ratio", fill = "Role tier")
                safe_write_plot(return_plot, file.path(fig_dir, "return_distributions.png"))

                gini_change_plot <- ggplot(market_gini_summary, aes(factor(stage), gini_change, fill = factor(stage))) +
                  geom_boxplot(outlier.alpha = 0.35, show.legend = FALSE) +
                  geom_point(position = position_jitter(width = 0.08), alpha = 0.8, size = 1.8) +
                  labs(title = "Change in market Gini from endowment to final balance", x = "Stage", y = "Gini change")
                safe_write_plot(gini_change_plot, file.path(fig_dir, "gini_change_by_stage.png"))

                print(return_distributions)
                print(market_gini_summary)
                print(gini_nonparametric_tests)
                print(return_bootstrap_intervals)
                """
            ),
            md(
                """
                ## Limitations

                The current export is small and structurally confounded, so the tables above are exploratory diagnostics only. They are not causal estimates, not DiD results, and not a basis for confirmatory inference.
                """
            ),
        ],
        "ark",
        "Ark R Kernel",
        "R",
    )


def tier2_notebook():
    return make_notebook(
        [
            md(
                """
                # Tier 2 ML Mechanisms

                This notebook is exploratory and uses fixed random seed 42. It focuses on predictive structure, not causal interpretation.
                """
            ),
            code(
                """
                from pathlib import Path
                import json
                import math
                import warnings

                import numpy as np
                import pandas as pd
                import matplotlib.pyplot as plt

                from sklearn.ensemble import IsolationForest, RandomForestRegressor, RandomForestClassifier
                from sklearn.inspection import permutation_importance
                from sklearn.linear_model import LogisticRegression, Ridge
                from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score, r2_score
                from sklearn.metrics.pairwise import cosine_similarity
                from sklearn.preprocessing import StandardScaler

                import lightgbm as lgb
                import shap

                np.random.seed(42)
                warnings.filterwarnings("ignore")

                ROOT = Path("..") if (Path("..") / "results" / "cache" / "panels").exists() else Path(".")
                RESULTS = ROOT / "results"
                CACHE = RESULTS / "cache" / "panels"
                TABLE_DIR = RESULTS / "tables" / "tier2"
                FIG_DIR = RESULTS / "figures" / "tier2"
                TABLE_DIR.mkdir(parents=True, exist_ok=True)
                FIG_DIR.mkdir(parents=True, exist_ok=True)

                market_panel = pd.read_csv(CACHE / "market_panel.csv")
                round_panel = pd.read_csv(CACHE / "round_panel.csv")
                trader_panel = pd.read_csv(CACHE / "trader_panel.csv")
                crra_panel = pd.read_csv(CACHE / "crra_panel.csv")
                trade_panel = pd.read_csv(CACHE / "trade_panel.csv")

                def session_folds(frame, session_col="session_id"):
                    folds = []
                    for sid in sorted(frame[session_col].dropna().unique()):
                        test_idx = frame.index[frame[session_col] == sid].to_numpy()
                        train_idx = frame.index[frame[session_col] != sid].to_numpy()
                        if len(train_idx) and len(test_idx):
                            folds.append((train_idx, test_idx))
                    return folds

                def participant_folds(frame, participant_col="participant_id"):
                    folds = []
                    for pid in sorted(frame[participant_col].dropna().unique()):
                        test_idx = frame.index[frame[participant_col] == pid].to_numpy()
                        train_idx = frame.index[frame[participant_col] != pid].to_numpy()
                        if len(train_idx) and len(test_idx):
                            folds.append((train_idx, test_idx))
                    return folds

                def to_numeric_frame(frame, cols):
                    out = frame[cols].copy()
                    for col in out.columns:
                        out[col] = pd.to_numeric(out[col], errors="coerce")
                    return out

                def fit_classifier(model_name, model, X, y, folds):
                    rows = []
                    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
                        X_train = X.iloc[train_idx]
                        X_test = X.iloc[test_idx]
                        y_train = y.iloc[train_idx]
                        y_test = y.iloc[test_idx]
                        if y_train.nunique() < 2 or y_test.nunique() < 1:
                            continue
                        fitted = model()
                        fitted.fit(X_train, y_train)
                        if hasattr(fitted, "predict_proba"):
                            probs = fitted.predict_proba(X_test)[:, 1]
                            preds = (probs >= 0.5).astype(int)
                            auc = roc_auc_score(y_test, probs) if y_test.nunique() > 1 else np.nan
                        else:
                            preds = fitted.predict(X_test)
                            auc = np.nan
                        rows.append({
                            "model": model_name,
                            "fold": fold_id,
                            "accuracy": accuracy_score(y_test, preds),
                            "auc": auc,
                            "n_test": len(test_idx),
                        })
                    return pd.DataFrame(rows)

                def fit_regressor(model_name, model, X, y, folds):
                    rows = []
                    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
                        X_train = X.iloc[train_idx]
                        X_test = X.iloc[test_idx]
                        y_train = y.iloc[train_idx]
                        y_test = y.iloc[test_idx]
                        if y_train.notna().sum() < 4 or y_test.notna().sum() < 1:
                            continue
                        fitted = model()
                        fitted.fit(X_train, y_train)
                        pred = fitted.predict(X_test)
                        rows.append({
                            "model": model_name,
                            "fold": fold_id,
                            "mae": mean_absolute_error(y_test, pred),
                            "r2": r2_score(y_test, pred) if y_test.nunique() > 1 else np.nan,
                            "n_test": len(test_idx),
                        })
                    return pd.DataFrame(rows)
                """
            ),
            code(
                """
                informed_df = trader_panel.copy().dropna(subset=["is_informed"])
                informed_df["target"] = informed_df["is_informed"].astype(int)
                informed_features = [
                    "avg_abs_price_impact", "directional_accuracy", "avg_entry_deviation_from_benchmark",
                    "yes_ratio", "avg_quantity", "trade_count", "stage",
                    "has_informed", "has_whale", "has_both"
                ]
                informed_features = [c for c in informed_features if c in informed_df.columns]
                X_inf = pd.get_dummies(informed_df[informed_features], drop_first=True)
                X_inf = X_inf.apply(pd.to_numeric, errors="coerce").fillna(X_inf.median(numeric_only=True)).fillna(0.0)
                y_inf = informed_df["target"]
                session_cv = session_folds(informed_df)

                baseline_rows = []
                for fold_id, (_, test_idx) in enumerate(session_cv, start=1):
                    y_test = y_inf.iloc[test_idx]
                    train_idx = session_cv[fold_id - 1][0]
                    majority = int(y_inf.iloc[train_idx].mean() >= 0.5)
                    preds = np.repeat(majority, len(test_idx))
                    baseline_rows.append({
                        "model": "majority",
                        "fold": fold_id,
                        "accuracy": accuracy_score(y_test, preds),
                        "auc": np.nan,
                        "n_test": len(test_idx),
                    })
                majority_cv = pd.DataFrame(baseline_rows)

                logistic_cv = fit_classifier(
                    "l1_logistic",
                    lambda: LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=42),
                    X_inf,
                    y_inf,
                    session_cv,
                )
                lgbm_cv = fit_classifier(
                    "lightgbm",
                    lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=42),
                    X_inf,
                    y_inf,
                    session_cv,
                )
                informed_cv = pd.concat([majority_cv, logistic_cv, lgbm_cv], ignore_index=True)
                informed_cv.to_csv(TABLE_DIR / "informed_role_cv.csv", index=False)

                informed_plot = informed_cv.groupby("model")[["accuracy", "auc"]].mean(numeric_only=True).reset_index().melt(id_vars="model")
                fig, ax = plt.subplots(figsize=(7, 4))
                for key, grp in informed_plot.groupby("variable"):
                    ax.plot(grp["model"], grp["value"], marker="o", label=key)
                ax.set_title("Informed-role classification")
                ax.set_ylabel("Score")
                ax.legend()
                fig.tight_layout()
                fig.savefig(FIG_DIR / "informed_role_cv.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                portability_rows = []
                for train_stage in sorted(informed_df["stage"].dropna().unique()):
                    for test_stage in sorted(informed_df["stage"].dropna().unique()):
                        train = informed_df[informed_df["stage"] == train_stage]
                        test = informed_df[informed_df["stage"] == test_stage]
                        if train["target"].nunique() < 2 or test["target"].nunique() < 1:
                            continue
                        model = LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=42)
                        X_train = pd.get_dummies(train[informed_features], drop_first=True)
                        X_test = pd.get_dummies(test[informed_features], drop_first=True)
                        X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)
                        X_train = X_train.fillna(0.0)
                        X_test = X_test.fillna(0.0)
                        model.fit(X_train, train["target"])
                        probs = model.predict_proba(X_test)[:, 1]
                        portability_rows.append({
                            "train_stage": train_stage,
                            "test_stage": test_stage,
                            "accuracy": accuracy_score(test["target"], (probs >= 0.5).astype(int)),
                            "auc": roc_auc_score(test["target"], probs) if test["target"].nunique() > 1 else np.nan,
                            "n_test": len(test),
                        })
                cross_stage_portability = pd.DataFrame(portability_rows)
                cross_stage_portability.to_csv(TABLE_DIR / "cross_stage_portability.csv", index=False)
                """
            ),
            code(
                """
                mispricing_df = round_panel.copy()
                mispricing_target = mispricing_df["abs_deviation_benchmark"]
                mispricing_features = [
                    "opening_price", "closing_price", "round_volume", "trade_count",
                    "whale_volume_share", "informed_trade_share", "posterior_consensus_equal",
                    "posterior_consensus_endowment", "aggregation_gap", "stage"
                ]
                mispricing_features = [c for c in mispricing_features if c in mispricing_df.columns]
                X_mis = pd.get_dummies(mispricing_df[mispricing_features], drop_first=True)
                X_mis = X_mis.apply(pd.to_numeric, errors="coerce").fillna(X_mis.median(numeric_only=True)).fillna(0.0)
                y_mis = pd.to_numeric(mispricing_target, errors="coerce")
                mispricing_cv_rows = []
                for model_name, model_factory in [
                    ("mean", None),
                    ("ridge", lambda: Ridge(alpha=1.0, random_state=42)),
                    ("random_forest", lambda: RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)),
                ]:
                    for fold_id, (train_idx, test_idx) in enumerate(session_folds(mispricing_df), start=1):
                        y_train = y_mis.iloc[train_idx]
                        y_test = y_mis.iloc[test_idx]
                        if model_name == "mean":
                            pred = np.repeat(y_train.mean(), len(test_idx))
                        else:
                            model = model_factory()
                            model.fit(X_mis.iloc[train_idx], y_train)
                            pred = model.predict(X_mis.iloc[test_idx])
                        mispricing_cv_rows.append({
                            "model": model_name,
                            "fold": fold_id,
                            "mae": mean_absolute_error(y_test, pred),
                            "r2": r2_score(y_test, pred) if y_test.nunique() > 1 else np.nan,
                        })
                mispricing_cv = pd.DataFrame(mispricing_cv_rows)
                mispricing_cv.to_csv(TABLE_DIR / "round_mispricing_cv.csv", index=False)

                leakage_cv_rows = []
                feature_sets = {
                    "primary": [c for c in mispricing_features if c not in {"aggregation_gap", "posterior_consensus_equal", "posterior_consensus_endowment"}],
                    "no_aggregation_gap": [c for c in mispricing_features if c != "aggregation_gap"],
                }
                for label, feature_cols in feature_sets.items():
                    X = pd.get_dummies(mispricing_df[feature_cols], drop_first=True)
                    X = X.apply(pd.to_numeric, errors="coerce").fillna(X.median(numeric_only=True)).fillna(0.0)
                    for fold_id, (train_idx, test_idx) in enumerate(session_folds(mispricing_df), start=1):
                        model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, random_state=42)
                        model.fit(X.iloc[train_idx], y_mis.iloc[train_idx])
                        pred = model.predict(X.iloc[test_idx])
                        leakage_cv_rows.append({
                            "model": label,
                            "fold": fold_id,
                            "mae": mean_absolute_error(y_mis.iloc[test_idx], pred),
                        })
                leakage_ablation = pd.DataFrame(leakage_cv_rows)
                leakage_ablation.to_csv(TABLE_DIR / "leakage_ablation.csv", index=False)

                mispricing_plot = mispricing_cv.groupby("model")[["mae", "r2"]].mean(numeric_only=True).reset_index().melt(id_vars="model")
                fig, ax = plt.subplots(figsize=(7, 4))
                for key, grp in mispricing_plot.groupby("variable"):
                    ax.plot(grp["model"], grp["value"], marker="o", label=key)
                ax.set_title("Round mispricing models")
                ax.legend()
                fig.tight_layout()
                fig.savefig(FIG_DIR / "round_mispricing_models.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                return_df = crra_panel.copy().dropna(subset=["return_ratio"])
                return_features = [
                    "stage", "switch_point", "risk_monotone", "is_whale", "has_informed",
                    "has_whale", "has_both", "trade_count", "avg_quantity", "directional_accuracy"
                ]
                return_features = [c for c in return_features if c in return_df.columns]
                X_ret = pd.get_dummies(return_df[return_features], drop_first=True)
                X_ret = X_ret.apply(pd.to_numeric, errors="coerce").fillna(X_ret.median(numeric_only=True)).fillna(0.0)
                y_ret = pd.to_numeric(return_df["return_ratio"], errors="coerce")

                session_return_rows = []
                for fold_id, (train_idx, test_idx) in enumerate(session_folds(return_df), start=1):
                    ridge = Ridge(alpha=1.0, random_state=42)
                    ridge.fit(X_ret.iloc[train_idx], y_ret.iloc[train_idx])
                    pred = ridge.predict(X_ret.iloc[test_idx])
                    session_return_rows.append({
                        "evaluation": "session_held_out",
                        "fold": fold_id,
                        "mae": mean_absolute_error(y_ret.iloc[test_idx], pred),
                        "r2": r2_score(y_ret.iloc[test_idx], pred) if y_ret.iloc[test_idx].nunique() > 1 else np.nan,
                    })
                for fold_id, (train_idx, test_idx) in enumerate(participant_folds(return_df), start=1):
                    ridge = Ridge(alpha=1.0, random_state=42)
                    ridge.fit(X_ret.iloc[train_idx], y_ret.iloc[train_idx])
                    pred = ridge.predict(X_ret.iloc[test_idx])
                    session_return_rows.append({
                        "evaluation": "participant_held_out",
                        "fold": fold_id,
                        "mae": mean_absolute_error(y_ret.iloc[test_idx], pred),
                        "r2": r2_score(y_ret.iloc[test_idx], pred) if y_ret.iloc[test_idx].nunique() > 1 else np.nan,
                    })
                return_prediction = pd.DataFrame(session_return_rows)
                return_prediction.to_csv(TABLE_DIR / "return_prediction.csv", index=False)

                return_plot = return_prediction.groupby("evaluation")[["mae", "r2"]].mean(numeric_only=True).reset_index().melt(id_vars="evaluation")
                fig, ax = plt.subplots(figsize=(7, 4))
                for key, grp in return_plot.groupby("variable"):
                    ax.plot(grp["evaluation"], grp["value"], marker="o", label=key)
                ax.set_title("Return prediction evaluation")
                ax.legend()
                fig.tight_layout()
                fig.savefig(FIG_DIR / "return_prediction.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                anomaly_features = [
                    "quantity_zscore", "impact_zscore_within_round", "entry_deviation_from_benchmark",
                    "cumulative_trade_seq", "stage", "trade_count", "has_informed", "has_whale", "has_both"
                ]
                anomaly_features = [c for c in anomaly_features if c in trade_panel.columns]
                X_anom = pd.get_dummies(trade_panel[anomaly_features], drop_first=True)
                X_anom = X_anom.apply(pd.to_numeric, errors="coerce").fillna(0.0)
                iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42)
                iso.fit(X_anom)
                trade_scores = trade_panel.copy()
                trade_scores["anomaly_score"] = -iso.decision_function(X_anom)
                trade_scores.sort_values("anomaly_score", ascending=False).head(50).to_csv(TABLE_DIR / "anomaly_scores.csv", index=False)

                if shap is not None:
                    final_model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=42)
                    final_model.fit(X_inf, y_inf)
                    sample = X_inf.sample(min(100, len(X_inf)), random_state=42)
                    explainer = shap.TreeExplainer(final_model)
                    shap_values = explainer.shap_values(sample)
                    if isinstance(shap_values, list):
                        shap_values = shap_values[-1]
                    shap_df = pd.DataFrame({
                        "feature": sample.columns,
                        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
                    }).sort_values("mean_abs_shap", ascending=False)
                    shap_df.to_csv(TABLE_DIR / "shap_summary.csv", index=False)

                    plt.figure(figsize=(7, 4))
                    plt.bar(shap_df["feature"], shap_df["mean_abs_shap"], color="#54a24b")
                    plt.xticks(rotation=45, ha="right")
                    plt.title("SHAP summary")
                    plt.tight_layout()
                    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150)
                    plt.close()

                importance = permutation_importance(final_model, X_inf, y_inf, n_repeats=10, random_state=42)
                importance_df = pd.DataFrame({
                    "feature": X_inf.columns,
                    "importance_mean": importance.importances_mean,
                    "importance_sd": importance.importances_std,
                }).sort_values("importance_mean", ascending=False)
                importance_df.to_csv(TABLE_DIR / "permutation_importance.csv", index=False)

                plt.figure(figsize=(7, 4))
                plt.bar(importance_df["feature"], importance_df["importance_mean"], color="#e45756")
                plt.xticks(rotation=45, ha="right")
                plt.title("Permutation importance")
                plt.tight_layout()
                plt.savefig(FIG_DIR / "permutation_importance.png", dpi=150)
                plt.close()
                """
            ),
            code(
                """
                strategy_df = trader_panel.copy()
                strategy_feature_cols = [
                    c for c in [
                        "avg_abs_price_impact", "directional_accuracy", "avg_entry_deviation_from_benchmark",
                        "yes_ratio", "avg_quantity", "trade_count"
                    ] if c in strategy_df.columns
                ]
                participant_vectors = strategy_df.groupby(["participant_id", "session_id"])[strategy_feature_cols].mean(numeric_only=True).reset_index()
                rows = []
                for pid, subset in participant_vectors.groupby("participant_id"):
                    vecs = subset[strategy_feature_cols].fillna(0.0).to_numpy()
                    if len(vecs) < 2:
                        continue
                    sim = cosine_similarity(vecs)
                    upper = sim[np.triu_indices_from(sim, k=1)]
                    rows.append({
                        "participant_id": pid,
                        "session_pairs": len(upper),
                        "mean_cosine_similarity": float(np.nanmean(upper)),
                        "min_cosine_similarity": float(np.nanmin(upper)),
                    })
                strategy_consistency = pd.DataFrame(rows)
                strategy_consistency.to_csv(TABLE_DIR / "strategy_consistency.csv", index=False)

                if not strategy_consistency.empty:
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.bar(strategy_consistency["participant_id"], strategy_consistency["mean_cosine_similarity"], color="#4c78a8")
                    ax.set_title("Cross-session strategy consistency")
                    ax.set_ylabel("Mean cosine similarity")
                    fig.tight_layout()
                    fig.savefig(FIG_DIR / "strategy_consistency.png", dpi=150)
                    plt.close(fig)
                """
            ),
            md(
                """
                ## Limitations

                The models above are used for exploratory mechanism checks. They should not be read as causal estimates, and the current sample is too confounded for confirmatory claims.
                """
            ),
        ],
        "python3",
        "Python 3 (ipykernel)",
        "python",
    )


def tier3_notebook():
    return make_notebook(
        [
            md(
                """
                # Tier 3 Heterogeneity and Protocol

                This notebook is a heterogeneous-association diagnostic and protocol sketch. It is intentionally non-confirmatory.
                """
            ),
            code(
                """
                from pathlib import Path
                import warnings

                import numpy as np
                import pandas as pd
                import matplotlib.pyplot as plt
                import statsmodels.formula.api as smf
                from econml.dml import CausalForestDML
                from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

                warnings.filterwarnings("ignore")
                np.random.seed(42)

                ROOT = Path("..") if (Path("..") / "results" / "cache" / "panels").exists() else Path(".")
                RESULTS = ROOT / "results"
                CACHE = RESULTS / "cache" / "panels"
                TABLE_DIR = RESULTS / "tables" / "tier3"
                FIG_DIR = RESULTS / "figures" / "tier3"
                TABLE_DIR.mkdir(parents=True, exist_ok=True)
                FIG_DIR.mkdir(parents=True, exist_ok=True)

                market_panel = pd.read_csv(CACHE / "market_panel.csv")
                round_panel = pd.read_csv(CACHE / "round_panel.csv")
                trader_panel = pd.read_csv(CACHE / "trader_panel.csv")
                crra_panel = pd.read_csv(CACHE / "crra_panel.csv")

                def gini(x):
                    x = np.sort(pd.to_numeric(pd.Series(x).dropna(), errors="coerce").to_numpy())
                    n = len(x)
                    if n == 0 or np.sum(x) == 0:
                        return np.nan
                    return (2 * np.sum(x * np.arange(1, n + 1))) / (n * np.sum(x)) - (n + 1) / n
                """
            ),
            code(
                """
                overlap = crra_panel.copy()
                overlap_summary = overlap.groupby("stage").agg(
                    n=("participant_id", "size"),
                    mean_switch_point=("switch_point", "mean"),
                    share_risk_monotone=("risk_monotone", "mean"),
                    share_whale=("is_whale", "mean"),
                    share_informed=("is_informed", "mean"),
                ).reset_index()
                overlap_summary.to_csv(TABLE_DIR / "overlap_diagnostics.csv", index=False)

                overlap_long = overlap_summary.melt(id_vars="stage")
                fig, ax = plt.subplots(figsize=(7, 4))
                for key, grp in overlap_long.groupby("variable"):
                    ax.plot(grp["stage"], grp["value"], marker="o", label=key)
                ax.set_title("Support and overlap diagnostics")
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(FIG_DIR / "overlap_diagnostics.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                risk_plot_df = crra_panel.groupby(["stage", "switch_point"], dropna=False).agg(
                    mean_return_ratio=("return_ratio", "mean"),
                    count=("return_ratio", "size")
                ).reset_index()
                risk_plot_df.to_csv(TABLE_DIR / "risk_moderation.csv", index=False)

                fig, ax = plt.subplots(figsize=(7, 4))
                for stage, grp in risk_plot_df.groupby("stage"):
                    ax.plot(grp["switch_point"], grp["mean_return_ratio"], marker="o", label=f"Stage {stage}")
                ax.set_title("Descriptive risk moderation")
                ax.set_xlabel("Holt-Laury switch point")
                ax.set_ylabel("Mean return ratio")
                ax.legend()
                fig.tight_layout()
                fig.savefig(FIG_DIR / "risk_moderation.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                interaction_df = crra_panel.copy().dropna(subset=["return_ratio", "switch_point"])
                interaction_model = smf.ols("return_ratio ~ is_informed * switch_point + is_whale + has_whale + has_both + trade_count", data=interaction_df).fit(cov_type="HC1")
                interaction_table = pd.DataFrame({
                    "term": interaction_model.params.index,
                    "estimate": interaction_model.params.values,
                    "std_error": interaction_model.bse.values,
                    "p_value": interaction_model.pvalues.values,
                })
                interaction_table.to_csv(TABLE_DIR / "interaction_regressions.csv", index=False)

                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(interaction_table["term"], interaction_table["estimate"], color="#f58518")
                ax.set_xticklabels(interaction_table["term"], rotation=45, ha="right")
                ax.set_title("Interaction regression coefficients")
                fig.tight_layout()
                fig.savefig(FIG_DIR / "interaction_regressions.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                cf_df = crra_panel.copy().dropna(subset=["return_ratio", "is_informed"])
                pre_treatment = [c for c in ["switch_point", "risk_monotone", "stage"] if c in cf_df.columns]
                X = cf_df[pre_treatment].copy()
                for col in X.columns:
                    X[col] = pd.to_numeric(X[col], errors="coerce")
                X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
                Y = cf_df["return_ratio"].astype(float).to_numpy()
                T = cf_df["is_informed"].astype(int).to_numpy()

                forest_rows = []
                try:
                    cf = CausalForestDML(
                        model_y=RandomForestRegressor(n_estimators=100, min_samples_leaf=4, random_state=42),
                        model_t=RandomForestClassifier(n_estimators=100, min_samples_leaf=4, random_state=42),
                        n_estimators=200,
                        min_samples_leaf=5,
                        min_samples_split=10,
                        max_depth=4,
                        discrete_treatment=True,
                        cv=2,
                        random_state=42,
                    )
                    cf.fit(Y, T, X=X)
                    effects = cf.effect(X.head(min(20, len(X))))
                    intervals = cf.effect_interval(X.head(min(20, len(X))))
                    for idx, effect in enumerate(np.atleast_1d(effects)):
                        forest_rows.append({
                            "row": idx,
                            "association_score": float(effect),
                            "lower": float(intervals[0][idx]),
                            "upper": float(intervals[1][idx]),
                        })
                except Exception as exc:
                    forest_rows.append({"row": 0, "association_score": np.nan, "lower": np.nan, "upper": np.nan, "note": str(exc)})
                forest_table = pd.DataFrame(forest_rows)
                forest_table.to_csv(TABLE_DIR / "forest_diagnostic.csv", index=False)

                fig, ax = plt.subplots(figsize=(7, 4))
                ax.errorbar(forest_table["row"], forest_table["association_score"], yerr=[
                    forest_table["association_score"] - forest_table["lower"],
                    forest_table["upper"] - forest_table["association_score"],
                ], fmt="o")
                ax.set_title("Heterogeneous-association forest diagnostic")
                ax.set_xlabel("Diagnostic row")
                ax.set_ylabel("Association score")
                fig.tight_layout()
                fig.savefig(FIG_DIR / "forest_diagnostic.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                sensitivity_df = crra_panel.copy().dropna(subset=["return_ratio", "switch_point"])
                base_model = smf.ols("return_ratio ~ is_informed * switch_point + has_whale + has_both", data=sensitivity_df).fit(cov_type="HC1")
                post_model = smf.ols("return_ratio ~ is_informed * switch_point + has_whale + has_both + trade_count + avg_quantity + directional_accuracy", data=sensitivity_df).fit(cov_type="HC1")
                sensitivity_table = pd.DataFrame({
                    "model": ["pre_treatment_only", "with_post_treatment_features"],
                    "r2": [base_model.rsquared, post_model.rsquared],
                    "nobs": [int(base_model.nobs), int(post_model.nobs)],
                })
                sensitivity_table.to_csv(TABLE_DIR / "post_treatment_sensitivity.csv", index=False)

                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(sensitivity_table["model"], sensitivity_table["r2"], color="#54a24b")
                ax.set_title("Sensitivity to post-treatment features")
                ax.set_ylabel("R-squared")
                fig.tight_layout()
                fig.savefig(FIG_DIR / "post_treatment_sensitivity.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                session_efficiency = round_panel.groupby("session_id").agg(
                    mean_abs_deviation=("abs_deviation_benchmark", "mean"),
                    mean_round_improvement=("round_improvement_index", "mean"),
                    mean_trade_volume=("round_volume", "mean")
                ).reset_index()
                session_risk = crra_panel.groupby("session_id").agg(
                    mean_switch_point=("switch_point", "mean"),
                    share_risk_monotone=("risk_monotone", "mean")
                ).reset_index()
                session_efficiency_risk = session_efficiency.merge(session_risk, on="session_id", how="left")
                session_efficiency_risk.to_csv(TABLE_DIR / "session_efficiency_risk.csv", index=False)

                fig, ax = plt.subplots(figsize=(7, 4))
                ax.scatter(session_efficiency_risk["mean_switch_point"], session_efficiency_risk["mean_abs_deviation"], s=80)
                for _, row in session_efficiency_risk.iterrows():
                    ax.annotate(str(row["session_id"]), (row["mean_switch_point"], row["mean_abs_deviation"]))
                ax.set_title("Session efficiency versus risk tolerance")
                ax.set_xlabel("Mean switch point")
                ax.set_ylabel("Mean abs deviation")
                fig.tight_layout()
                fig.savefig(FIG_DIR / "session_efficiency_risk.png", dpi=150)
                plt.close(fig)
                """
            ),
            code(
                """
                confirmatory_protocol = pd.DataFrame([
                    {"requirement": "counterbalanced_stage_order", "status": "required", "detail": "Stage order must be orthogonal to scenario order."},
                    {"requirement": "counterbalanced_scenarios", "status": "required", "detail": "Scenarios must rotate across participants and sessions."},
                    {"requirement": "counterbalanced_role_assignments", "status": "required", "detail": "Role assignments must be balanced before any causal terminology is used."},
                    {"requirement": "pre_register_estimand", "status": "required", "detail": "Confirmatory estimands need to be fixed before data collection."},
                ])
                confirmatory_protocol.to_csv(TABLE_DIR / "confirmatory_protocol.csv", index=False)

                power_specification = pd.DataFrame([
                    {"component": "sample_size", "specification": "Power simulation required before confirmatory claims"},
                    {"component": "effect_size", "specification": "Use design-specific minimum detectable effect"},
                    {"component": "causal_language_gate", "specification": "Only after counterbalanced design and power evidence"},
                ])
                power_specification.to_csv(TABLE_DIR / "power_specification.csv", index=False)
                """
            ),
            md(
                """
                ## Limitations and Protocol

                Current forest output is a heterogeneous-association diagnostic only. Causal language is not permitted until the future confirmatory protocol is satisfied and power is checked under a counterbalanced design.
                """
            ),
        ],
        "python3",
        "Python 3 (ipykernel)",
        "python",
    )


def write_notebook(path: Path, notebook):
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, path)


def main():
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    write_notebook(NOTEBOOK_DIR / "01_tier1_econometric_baseline.ipynb", tier1_notebook())
    write_notebook(NOTEBOOK_DIR / "02_tier2_ml_mechanisms.ipynb", tier2_notebook())
    write_notebook(NOTEBOOK_DIR / "03_tier3_heterogeneity_protocol.ipynb", tier3_notebook())


if __name__ == "__main__":
    main()
