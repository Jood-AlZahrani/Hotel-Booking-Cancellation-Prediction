# Leakage-Aware Prediction of Hotel Booking Cancellations

**CPCS433 – Artificial Intelligence Topics | Group 14**  
King Abdulaziz University, Faculty of Computing and Information Technology

## Overview

This project compares Logistic Regression (LR) and Random Forest (RF) for predicting hotel booking cancellations. Both models use a shared stratified group split and common evaluation metrics, with model-specific preprocessing and tuning. The study examines potentially leakage-prone features, model ablations, daily cancellation estimates, and cross-hotel generalization.

## Team members

| Pair | Members | Algorithm |
|---|---|---|
| 1 | Jumanah Ibrahim Mosawa, Haneen Sami Al-Youbi | Logistic Regression |
| 2 | Arwa Ali Al-Qahtani, Jood Faisal Al-Zahrani | Random Forest |

The team worked on a shared dataset and compared the two models in the final study.

## Dataset

- [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- Original dataset publication: N. António, A. de Almeida, and L. Nunes, “Hotel booking demand datasets,” *Data in Brief*, vol. 22, pp. 41–49, 2019. [DOI](https://doi.org/10.1016/j.dib.2018.11.126).
- 119,390 booking records from a city hotel and a resort hotel in Portugal, with 32 original columns.
- Target: `is_canceled` (1 = canceled, 0 = not canceled).
- The main models exclude `reservation_status` and `reservation_status_date`. The reduced-feature models also exclude `assigned_room_type`, `required_car_parking_spaces`, `country`, `booking_changes`, and `days_in_waiting_list`.
- The dataset is not redistributed in this repository. Download `hotel_bookings.csv` from Kaggle before running the notebook.

## Repository structure

```text
Hotel_Booking_Cancellation.ipynb    # Final notebook with saved outputs
README.md                          # Project overview and execution instructions
requirements.txt                   # Python dependencies
.gitignore                         # Excludes local data, models and generated exports
results/                           # 28 exported CSV tables
figures/                           # 16 exported PNG figures
```

## How to reproduce the experiments

### Option 1: Google Colab (recommended)

1. Download `Hotel_Booking_Cancellation.ipynb` from this repository.
2. Download and extract the Kaggle dataset. Upload `hotel_bookings.csv` directly to My Drive in Google Drive.
3. Open [Google Colab](https://colab.research.google.com/), select **File > Upload notebook**, and select the notebook.
4. Select a CPU runtime. High-RAM CPU can be useful if available; GPU acceleration is not required for these scikit-learn models.
5. Select **Runtime > Run all** and authorize Drive mounting when prompted.
6. The notebook reads `/content/drive/MyDrive/hotel_bookings.csv`. It saves outputs under `/content/drive/MyDrive/Hotel_Cancellation_Project_Results_v6` and creates `Hotel_Cancellation_Project_Results_v6.zip` in the Colab runtime.

The full run includes cross-validation, ablations and cross-hotel evaluation and may take substantial time depending on CPU and memory resources. `RUN_CROSS_HOTEL = True` enables the cross-hotel experiments; leave it enabled for the complete study.

### Option 2: Local Jupyter Notebook

Download or clone the repository, and place `hotel_bookings.csv` next to the notebook. From the repository directory, run:

```bash
python -m pip install -r requirements.txt
jupyter notebook Hotel_Booking_Cancellation.ipynb
```

Run all cells in order. Local execution writes the generated results to `Hotel_Cancellation_Project_Results_v6/` and creates a ZIP in the working directory. The final saved notebook records pandas 2.2.3, NumPy 2.4.6 and scikit-learn 1.6.1; other dependency versions were not recorded, so they are not pinned. Use a Python version compatible with the listed packages. The random seed is 42. Results may vary across environments or library versions.

## Notebook organization

| Part | Description |
|---|---|
| A | Shared dataset inspection, leakage controls, grouped split and preprocessing |
| B | Logistic Regression model selection, threshold tuning, ablation, and evaluation |
| C | Random Forest grid search, hyperparameter comparison, feature importance, and reduced-feature evaluation |
| D | Daily cancellation estimates based on predicted probabilities |
| E | Cross-hotel generalization in both directions |

## Main results

The held-out test set contains 23,689 bookings; 95,701 bookings were used for training. The canceled class is positive. Values below are rounded to three decimals from the final Version 6 exports.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LR (main) | 0.836 | 0.752 | 0.816 | 0.783 | 0.915 |
| LR (reduced features) | 0.805 | 0.732 | 0.727 | 0.729 | 0.861 |
| RF (main) | 0.867 | 0.822 | 0.808 | 0.815 | 0.934 |
| RF (reduced features) | 0.827 | 0.792 | 0.708 | 0.748 | 0.881 |

RF obtained the highest F1 and ROC-AUC in the main comparison. LR achieved the lowest daily cancellation mean absolute error (1.970), compared with 5.079 for the rate-based baseline. Feature removal reduced both models' classification performance. Cross-hotel transfer was asymmetric: training on the resort hotel and testing on the city hotel gave higher F1 scores for both models than the opposite direction.

Selected result files:

- [Main and reduced-feature comparison](results/leakage_model_comparison.csv)
- [LR ablation study](results/logistic_ablation_study.csv)
- [RF grid search and ablation settings](results/random_forest_grid_search_results.csv)
- [Daily cancellation comparison](results/daily_cancellation_leakage_comparison.csv)
- [Cross-hotel metrics](results/cross_hotel_metrics.csv)
- [RF confusion matrices](figures/random_forest_leakage_confusion_matrices.png)
- [Cross-hotel comparison figure](figures/cross_hotel_generalization.png)

## Limitations

The main split is grouped and stratified rather than chronological. The availability of all remaining predictors at booking time cannot be guaranteed. The cross-hotel experiment covers only two properties. The daily estimates count bookings in the test subset rather than full future room demand. The RF search grid is limited and its classification threshold is fixed at 0.50.

## Reproducibility and generated files

The notebook includes the saved outputs of the final run. The `results/` and `figures/` directories contain the CSV and PNG exports from that run. Large fitted `.joblib` models and the original complete results ZIP are excluded from version control; they are generated by the notebook when executed. The README's recorded results describe the uploaded final run, not an independent retraining.

## Development history

The earlier notebook versions (v4 and v5) and the final version (v6) were imported into GitHub during repository setup to document the actual development stages. The commit timestamps reflect when the files were imported, not when the original experiments were developed.
