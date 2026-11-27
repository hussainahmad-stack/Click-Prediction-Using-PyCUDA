# Click Prediction Using PyCUDA

## Project Overview
This project focuses on predicting whether a user will click on a search advertisement using Machine Learning and GPU parallel computing.

We implement Logistic Regression using Python and custom CUDA kernels through PyCUDA. The GPU accelerates feature standardization, probability prediction, gradient calculation, and confusion matrix evaluation.

The project also compares CPU and GPU execution times to analyze the performance benefits of parallel computing.

## Course Information
- **University:** The University of Lahore
- **Program:** BS Computer Science
- **Semester:** 7th Semester
- **Course:** Parallel and Distributed Computing
- **Date:** November 27, 2026

## Team Members

| Name | Responsibility |
|---|---|
| Hussain Ahmad | Setup and Data Preparation |
| Ali Raza | Model Training |
| Hanan Zubair | Testing and Performance Evaluation |

## Technologies Used
- Python
- PyCUDA
- NVIDIA CUDA
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Dataset
**Click_prediction_small (OpenML ID: 43901)**

The dataset is derived from KDD Cup 2012 search advertising data. It contains information about advertisement impressions and user interactions.

The target variable is `click`:
- `1` = User clicked the advertisement.
- `0` = User did not click the advertisement.

## Methodology
1. Load and preprocess the dataset.
2. Split data into 80% training and 20% testing.
3. Encode categorical ID features.
4. Standardize numerical features using GPU.
5. Implement Logistic Regression using Gradient Descent.
6. Execute custom CUDA kernels through PyCUDA.
7. Evaluate predictions using Accuracy, Precision, Recall, F1 Score, and ROC AUC.
8. Compare CPU and GPU execution performance.

## CUDA Kernel Implementation

The project implements four custom CUDA kernels:

1. **Standardization Kernel:** Performs feature standardization in parallel.
2. **Prediction Kernel:** Calculates prediction probabilities for multiple rows.
3. **Gradient Kernel:** Computes gradient values for model training.
4. **Confusion Matrix Kernel:** Counts correct and incorrect predictions using atomic operations.

## Performance Evaluation
The project evaluates:
- Model accuracy and prediction quality.
- CPU versus GPU training time.
- CPU versus GPU prediction time.
- GPU computation time with and without data transfer.

*Actual performance results and graphs will be added after final testing.*

## Project Objectives
- Apply parallel computing concepts to a real-world machine learning problem.
- Understand GPU programming using CUDA and PyCUDA.
- Implement custom CUDA kernels.
- Analyze CPU and GPU performance differences.

## Future Improvements
- Experiment with advanced machine learning algorithms.
- Improve GPU-based training.
- Test larger datasets.
- Explore more efficient CUDA kernel implementations.

## Authors
**Hussain Ahmad | Ali Raza | Hanan Zubair**

The University of Lahore  
BS Computer Science – 7th Semester

## References
1. OpenML – Click_prediction_small Dataset (ID: 43901).
2. KDD Cup 2012 Search Advertising Dataset.
3. Parallel and Distributed Computing Course Notes.
