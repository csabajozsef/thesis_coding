# Cora under the fair protocol

Generated from `results/cora_runs.csv` by `scripts/run_cora.py` (or `--summary-only`). Test accuracy, mean ± sample std over seeds; n = number of seeds. Selection (epochs, early stopping) used validation only; test was scored once per run. Best mean per split in bold.

| Method | Classifier | public | random_60_20_20 |
|---|---|---|---|
| appnp | (end-to-end) | 0.827 ± 0.009 (n=10) | 0.890 ± 0.013 (n=10) |
| appnp_tuned | (end-to-end) | **0.829 ± 0.009 (n=10)** | **0.892 ± 0.014 (n=10)** |
| bow | Decision Tree | 0.499 ± 0.004 (n=10) | 0.638 ± 0.015 (n=10) |
| bow | Gradient Boosting | 0.535 ± 0.007 (n=10) | 0.736 ± 0.013 (n=10) |
| bow | KNN | 0.251 ± 0.000 (n=10) | 0.457 ± 0.020 (n=10) |
| bow | Logistic Regression | 0.576 ± 0.000 (n=10) | 0.751 ± 0.011 (n=10) |
| bow | MLP | 0.507 ± 0.011 (n=10) | 0.745 ± 0.009 (n=10) |
| bow | Random Forest | 0.569 ± 0.007 (n=10) | 0.747 ± 0.012 (n=10) |
| bow | SVM | 0.560 ± 0.000 (n=10) | 0.715 ± 0.016 (n=10) |
| bow_dgi | Decision Tree | 0.498 ± 0.042 (n=10) | 0.702 ± 0.025 (n=10) |
| bow_dgi | Gradient Boosting | 0.626 ± 0.041 (n=10) | 0.857 ± 0.015 (n=10) |
| bow_dgi | KNN | 0.393 ± 0.052 (n=10) | 0.480 ± 0.050 (n=10) |
| bow_dgi | Logistic Regression | 0.784 ± 0.007 (n=10) | 0.846 ± 0.012 (n=10) |
| bow_dgi | MLP | 0.727 ± 0.027 (n=10) | 0.830 ± 0.018 (n=10) |
| bow_dgi | Random Forest | 0.787 ± 0.011 (n=10) | 0.860 ± 0.018 (n=10) |
| bow_dgi | SVM | 0.752 ± 0.014 (n=10) | 0.801 ± 0.018 (n=10) |
| bow_node2vec | Decision Tree | 0.412 ± 0.038 (n=10) | 0.662 ± 0.023 (n=10) |
| bow_node2vec | Gradient Boosting | 0.609 ± 0.018 (n=10) | 0.837 ± 0.014 (n=10) |
| bow_node2vec | KNN | 0.240 ± 0.018 (n=10) | 0.412 ± 0.043 (n=10) |
| bow_node2vec | Logistic Regression | 0.681 ± 0.010 (n=10) | 0.823 ± 0.013 (n=10) |
| bow_node2vec | MLP | 0.561 ± 0.008 (n=10) | 0.785 ± 0.017 (n=10) |
| bow_node2vec | Random Forest | 0.689 ± 0.011 (n=10) | 0.834 ± 0.013 (n=10) |
| bow_node2vec | SVM | 0.552 ± 0.022 (n=10) | 0.709 ± 0.019 (n=10) |
| bow_node2vec_gcn | (end-to-end) | 0.786 ± 0.014 (n=10) | 0.873 ± 0.019 (n=10) |
| bow_node2vec_mlp | (end-to-end) | 0.677 ± 0.021 (n=10) | 0.826 ± 0.017 (n=10) |
| bow_trainnbr_labels | Decision Tree | 0.488 ± 0.009 (n=10) | 0.770 ± 0.022 (n=10) |
| bow_trainnbr_labels | Gradient Boosting | 0.525 ± 0.007 (n=10) | 0.843 ± 0.017 (n=10) |
| bow_trainnbr_labels | KNN | 0.248 ± 0.000 (n=10) | 0.688 ± 0.024 (n=10) |
| bow_trainnbr_labels | Logistic Regression | 0.594 ± 0.000 (n=10) | 0.847 ± 0.021 (n=10) |
| bow_trainnbr_labels | MLP | 0.526 ± 0.011 (n=10) | 0.825 ± 0.014 (n=10) |
| bow_trainnbr_labels | Random Forest | 0.591 ± 0.009 (n=10) | 0.857 ± 0.014 (n=10) |
| bow_trainnbr_labels | SVM | 0.581 ± 0.000 (n=10) | 0.844 ± 0.018 (n=10) |
| correct_and_smooth | Logistic Regression + C&S | 0.782 ± 0.000 (n=10) | 0.886 ± 0.009 (n=10) |
| dgi | Decision Tree | 0.495 ± 0.039 (n=10) | 0.706 ± 0.025 (n=10) |
| dgi | Gradient Boosting | 0.643 ± 0.037 (n=10) | 0.854 ± 0.015 (n=10) |
| dgi | KNN | 0.639 ± 0.023 (n=10) | 0.823 ± 0.013 (n=10) |
| dgi | Logistic Regression | 0.822 ± 0.006 (n=10) | 0.866 ± 0.010 (n=10) |
| dgi | MLP | 0.805 ± 0.005 (n=10) | 0.857 ± 0.015 (n=10) |
| dgi | Random Forest | 0.796 ± 0.010 (n=10) | 0.861 ± 0.016 (n=10) |
| dgi | SVM | 0.820 ± 0.006 (n=10) | 0.873 ± 0.011 (n=10) |
| gat | (end-to-end) | 0.813 ± 0.010 (n=10) | 0.886 ± 0.016 (n=10) |
| gat_tuned | (end-to-end) | 0.804 ± 0.015 (n=10) | 0.881 ± 0.014 (n=10) |
| gcn | (end-to-end) | 0.803 ± 0.011 (n=10) | 0.880 ± 0.013 (n=10) |
| gcn_tuned | (end-to-end) | 0.811 ± 0.006 (n=10) | 0.875 ± 0.018 (n=10) |
| graphsage_sup | (end-to-end) | 0.790 ± 0.006 (n=10) | 0.881 ± 0.018 (n=10) |
| graphsage_sup_tuned | (end-to-end) | 0.791 ± 0.008 (n=10) | 0.884 ± 0.022 (n=10) |
| graphsage_unsup | Decision Tree | 0.573 ± 0.048 (n=10) | 0.748 ± 0.019 (n=10) |
| graphsage_unsup | Gradient Boosting | 0.694 ± 0.030 (n=10) | 0.838 ± 0.017 (n=10) |
| graphsage_unsup | KNN | 0.732 ± 0.023 (n=10) | 0.839 ± 0.017 (n=10) |
| graphsage_unsup | Logistic Regression | 0.775 ± 0.011 (n=10) | 0.832 ± 0.022 (n=10) |
| graphsage_unsup | MLP | 0.766 ± 0.017 (n=10) | 0.860 ± 0.021 (n=10) |
| graphsage_unsup | Random Forest | 0.768 ± 0.018 (n=10) | 0.862 ± 0.020 (n=10) |
| graphsage_unsup | SVM | 0.788 ± 0.012 (n=10) | 0.857 ± 0.016 (n=10) |
| graphsage_unsup_rw | Decision Tree | 0.599 ± 0.032 (n=10) | 0.775 ± 0.018 (n=10) |
| graphsage_unsup_rw | Gradient Boosting | 0.698 ± 0.024 (n=10) | 0.841 ± 0.013 (n=10) |
| graphsage_unsup_rw | KNN | 0.716 ± 0.018 (n=10) | 0.840 ± 0.017 (n=10) |
| graphsage_unsup_rw | Logistic Regression | 0.775 ± 0.012 (n=10) | 0.822 ± 0.015 (n=10) |
| graphsage_unsup_rw | MLP | 0.765 ± 0.008 (n=10) | 0.858 ± 0.019 (n=10) |
| graphsage_unsup_rw | Random Forest | 0.777 ± 0.014 (n=10) | 0.863 ± 0.015 (n=10) |
| graphsage_unsup_rw | SVM | 0.791 ± 0.010 (n=10) | 0.851 ± 0.016 (n=10) |
| graphsage_unsup_rw_sampled | Decision Tree | 0.554 ± 0.045 (n=10) | 0.731 ± 0.015 (n=10) |
| graphsage_unsup_rw_sampled | Gradient Boosting | 0.675 ± 0.025 (n=10) | 0.829 ± 0.018 (n=10) |
| graphsage_unsup_rw_sampled | KNN | 0.692 ± 0.019 (n=10) | 0.830 ± 0.013 (n=10) |
| graphsage_unsup_rw_sampled | Logistic Regression | 0.764 ± 0.014 (n=10) | 0.823 ± 0.018 (n=10) |
| graphsage_unsup_rw_sampled | MLP | 0.752 ± 0.013 (n=10) | 0.844 ± 0.018 (n=10) |
| graphsage_unsup_rw_sampled | Random Forest | 0.751 ± 0.018 (n=10) | 0.851 ± 0.018 (n=10) |
| graphsage_unsup_rw_sampled | SVM | 0.776 ± 0.010 (n=10) | 0.847 ± 0.017 (n=10) |
| label_propagation | (none) | 0.713 ± 0.000 (n=10) | 0.851 ± 0.016 (n=10) |
| mlp | (end-to-end) | 0.572 ± 0.012 (n=10) | 0.761 ± 0.014 (n=10) |
| mlp_tuned | (end-to-end) | 0.609 ± 0.014 (n=10) | 0.773 ± 0.014 (n=10) |
| node2vec | Decision Tree | 0.408 ± 0.029 (n=10) | 0.604 ± 0.022 (n=10) |
| node2vec | Gradient Boosting | 0.564 ± 0.024 (n=10) | 0.811 ± 0.013 (n=10) |
| node2vec | KNN | 0.545 ± 0.032 (n=10) | 0.792 ± 0.010 (n=10) |
| node2vec | Logistic Regression | 0.713 ± 0.009 (n=10) | 0.807 ± 0.017 (n=10) |
| node2vec | MLP | 0.693 ± 0.008 (n=10) | 0.816 ± 0.022 (n=10) |
| node2vec | Random Forest | 0.667 ± 0.011 (n=10) | 0.826 ± 0.015 (n=10) |
| node2vec | SVM | 0.716 ± 0.011 (n=10) | 0.815 ± 0.015 (n=10) |
| node2vec_pecanpy_precomp | Decision Tree | 0.460 ± 0.018 (n=10) | 0.707 ± 0.017 (n=10) |
| node2vec_pecanpy_precomp | Gradient Boosting | 0.601 ± 0.036 (n=10) | 0.818 ± 0.017 (n=10) |
| node2vec_pecanpy_precomp | KNN | 0.670 ± 0.011 (n=10) | 0.812 ± 0.017 (n=10) |
| node2vec_pecanpy_precomp | Logistic Regression | 0.710 ± 0.018 (n=10) | 0.828 ± 0.019 (n=10) |
| node2vec_pecanpy_precomp | MLP | 0.690 ± 0.023 (n=10) | 0.835 ± 0.019 (n=10) |
| node2vec_pecanpy_precomp | Random Forest | 0.705 ± 0.014 (n=10) | 0.852 ± 0.017 (n=10) |
| node2vec_pecanpy_precomp | SVM | 0.742 ± 0.007 (n=10) | 0.840 ± 0.015 (n=10) |
| node2vec_pecanpy_sparseotf | Decision Tree | 0.485 ± 0.019 (n=10) | 0.698 ± 0.023 (n=10) |
| node2vec_pecanpy_sparseotf | Gradient Boosting | 0.593 ± 0.023 (n=10) | 0.824 ± 0.021 (n=10) |
| node2vec_pecanpy_sparseotf | KNN | 0.666 ± 0.013 (n=10) | 0.812 ± 0.014 (n=10) |
| node2vec_pecanpy_sparseotf | Logistic Regression | 0.705 ± 0.009 (n=10) | 0.823 ± 0.014 (n=10) |
| node2vec_pecanpy_sparseotf | MLP | 0.688 ± 0.013 (n=10) | 0.832 ± 0.019 (n=10) |
| node2vec_pecanpy_sparseotf | Random Forest | 0.706 ± 0.014 (n=10) | 0.856 ± 0.019 (n=10) |
| node2vec_pecanpy_sparseotf | SVM | 0.736 ± 0.005 (n=10) | 0.838 ± 0.013 (n=10) |
| node2vec_tuned | Decision Tree | 0.399 ± 0.046 (n=10) | 0.594 ± 0.015 (n=10) |
| node2vec_tuned | Gradient Boosting | 0.555 ± 0.026 (n=10) | 0.790 ± 0.016 (n=10) |
| node2vec_tuned | KNN | 0.594 ± 0.020 (n=10) | 0.808 ± 0.016 (n=10) |
| node2vec_tuned | Logistic Regression | 0.705 ± 0.009 (n=10) | 0.803 ± 0.020 (n=10) |
| node2vec_tuned | MLP | 0.681 ± 0.021 (n=10) | 0.819 ± 0.019 (n=10) |
| node2vec_tuned | Random Forest | 0.671 ± 0.011 (n=10) | 0.800 ± 0.011 (n=10) |
| node2vec_tuned | SVM | 0.735 ± 0.008 (n=10) | 0.830 ± 0.015 (n=10) |
| sgc | (end-to-end) | 0.817 ± 0.007 (n=10) | 0.872 ± 0.014 (n=10) |
| sgc_tuned | (end-to-end) | 0.817 ± 0.004 (n=10) | 0.878 ± 0.012 (n=10) |
