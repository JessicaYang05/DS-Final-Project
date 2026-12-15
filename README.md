# DS-Final-Project
### Note: Since we both were not familiar with Github, Professor Aljabbouli gave us permission to load everything in one here, as he said that we could each just list what we did (which we do at the bottom). Both of us agree that we have done equal work. 

# Do Social Life Factors Improve Predictions of Student Academic Success?

**Course:** Programming Tools for Data Science (CSCI-UA 381)
**Group members:** Jessica Yang and Kyla Tsang

## 1. Project Overview

Student academic success may depend on both what happens inside the classroom and what happens outside it. While study time and previous academic failures are commonly associated with academic performance, social factors such as alcohol consumption, going out with friends, romantic relationships, free time, and extracurricular activities may also provide useful information. Understanding whether these factors improve predictions of academic outcomes could help school counselors identify students who may become at risk of failing and provide appropriate support preemptively.

This project uses data from Portuguese secondary school students to investigate whether social life factors improve predictions of passing or failing compared with academic factors alone. We also examine whether the additional predictive value of social factors differs between Mathematics and Portuguese language courses.

### Research Questions

1. Can social life factors improve predictions of whether a student passes or fails beyond academic factors and demographic controls?
2. If the social life factors add predictive value, does this differ between Mathematics and Portuguese courses?

## 2. Dataset and Data Retrieval

We use a UCI Student Performance dataset (https://archive.ics.uci.edu/dataset/320/student+performance), which contains school-related, demographic, and social information collected from students at two Portuguese secondary schools through school reports and questionnaires during the 2005–2006 school year.

Both datasets are loaded separately using `pandas.read_csv()`. We analyze the two courses separately instead of treating all course records as independent students, since some students appear in both datasets.

### Variables

The outcome variable is constructed using the final grade (`G3`), measured on a scale from 0 to 20 (Portuguese grading):

- **Pass (1):** final grade of 10 or higher.
- **Fail (0):** final grade below 10.

The predictors are divided into three categories: 

- **Academic:** `studytime` (weekly study time), `failures` (previous academic failures), `absences` (school absences)
- **Social:** `Dalc` (weekday alcohol consumption), `Walc` (weekend alcohol consumption), `goout` (going out with friends), `freetime` (free time after school), `romantic` (in a romantic relationship), `activities` (does extracurricular activities) 
- **Demographic:**  `age`, `sex`, `school` (which school), `famsize` (size of family), `Medu` (mother’s education), `Fedu` (father’s education)

## 3. Data Preprocessing

We checked both datasets for missing values and duplicate rows. Neither dataset contained missing values or exact duplicate rows, so no observations were removed for these reasons.

We transformed the final grade (`G3`) into a binary pass/fail outcome and excluded `G1`, `G2`, and `G3` from the predictor set. We made a dictionary of predictor sets (Academic + Controls = Academic factors and demographic controls, Social + Controls = Social factors and demographic controls, Combined + Controls = Academic factors, social factors, and demographic controls). Keeping the demographic controls consistent allows us to compare the predictive contribution of academic and social factors more directly. We also made a preprocessor that standardizes numeric features using `StandardScaler` and transforms categorical features using `OneHotEncoder(drop="if_binary")`. 

## 4. Exploratory Data Analysis (EDA)

We used descriptive counts, summary statistics, final grade distributions, Pearson correlations, and grouped pass rates (percentage-point comparisons) to examine the patterns and relationships between variables. Visualizations include count plots, histograms, horizontal correlation bar charts, and grouped bar charts. We have takeaways for each in the notebook. 

### Majority-Class Baseline

Before training our models, we established a majority-class baseline that predicts every student will pass. It achieves 67.09% accuracy in Mathematics and 84.59% in Portuguese. However, it identifies none of the failing students, resulting in 0% fail recall, 0% fail F1 score, and 50% balanced accuracy in both courses.

### Machine Learning Models

We trained two classification models for each course and each of the three predictor sets:

- **Logistic regression:** a model that estimates the probability of passing. We set `max_iter=1000` and classify probabilities greater than or equal to 0.5 as passing.
- **Decision tree:** a model that uses feature-based decision rules to classify students and can capture nonlinear relationships. We tuned the maximum tree depth over [2, 3, 4, 5, 6, None] using GridSearchCV with balanced accuracy as the scoring metric, and also classified predicted probabilities greater than or equal to 0.5 as passing.

We used stratified five-fold cross-validation with shuffling. Stratification maintains approximately the same pass/fail proportions across folds. Decision tree hyperparameter tuning uses an additional stratified five-fold cross-validation procedure inside each outer training fold. Out-of-fold predictions are used for evaluation, rather than relying on a single train-test split.

**Logistic Regression Findings:** For Math, the model using academic factors and demographic controls achieves the highest accuracy of 71.14%. Adding social factors decreases the accuracy to 69.37%. All the models perform at or above the baseline (67.1%). For Portuguese, the combined model achieves the highest accuracy of 86.13%, although the improvement over the academic model is very small (about 0.15 percentage points). All the models perform very similarly to the baseline (84.6%).

**Decision Tree Findings:** For Math, the model using academic factors and demographic controls ties with the combined model at 69.87% accuracy. Both models perform better than the baseline (67.1%). For Portuguese, the model using academic factors and demographic controls has the highest accuracy at 84.59% (almost exactly the baseline of 84.6%), and adding social factors decreases the accuracy to 83.82%.

These results from Logistic Regression and Decision Tree suggest that adding social factors may not improve our ability to predict whether students pass or fail. However, we need further evaluation using other performance metrics and statistical tests before drawing conclusions.

## 6. Model Evaluation and Results

We use five evaluation metrics to account for class imbalance and assess how well the models identify failing students: Accuracy, balanced accuracy, F1 score (fail), recall (fail), and ROC-AUC.

Logistic regression achieves the highest overall accuracy in both courses: 71.14% in Mathematics using academic factors and 86.13% in Portuguese using combined factors. However, decision trees using academic factors achieve the highest balanced accuracy, fail recall, and fail F1 score in both courses. Logistic regression achieves the highest ROC-AUC in both courses, using combined factors in Mathematics and academic factors in Portuguese.

The models using social factors and demographic controls do not exceed baseline accuracy in either course. Adding social factors to academic predictors produces small and inconsistent changes in performance, rather than a consistent improvement. Grouped performance charts compare the models against the majority-class baseline for all five metrics.

## 7. Statistical Analysis

### Paired Bootstrap Confidence Intervals

To determine whether adding social factors produces meaningful differences in model performance, we compare the Combined + Controls and Academic + Controls models using paired bootstrapping. We generate 5,000 resamples with replacement, maintaining the original pass/fail proportions and evaluating both models on the same resampled observations. We calculate the performance difference (Combined minus Academic) for each metric and construct 95% percentile confidence intervals.

A confidence interval that includes zero does not provide sufficient evidence of a difference under this procedure. Only 2 of the 20 comparisons have intervals excluding zero:

We found that adding social factors reduces the decision tree's recall for failing Mathematics students by 10.77 percentage points and reduces its ROC-AUC for Portuguese by 0.0803. All logistic regression confidence intervals include zero in both courses. Overall, the results do not provide evidence that social factors improve predictive performance beyond academic factors and demographic controls. 

### Cross-Course Bootstrap Confidence Intervals

To examine whether the predictive value of social factors differs between courses, we account for potential overlap between the datasets by matching records using 13 shared student characteristics. This identifies 366 shared student groups and 662 total groups.

We resample these groups with replacement 5,000 times, keeping potentially matching records together across courses. For each metric, we calculate the difference between the improvement in Mathematics and the improvement in Portuguese:

`(Math Combined − Math Academic) − (Portuguese Combined − Portuguese Academic)`

All 10 cross-course confidence intervals include zero. Therefore, we find insufficient evidence that the additional predictive value of social factors differs between Mathematics and Portuguese for either model.

## 8. Conclusion and Recommendations

The goal of this project was to determine whether adding social factors improves our ability to predict whether students pass or fail and whether their predictive value differs between Math and Portuguese.

Across both courses, models using academic factors and demographic controls generally performed better than models using social factors and demographic controls. Although adding social factors slightly improved some performance metrics, none of these improvements were statistically significant. In some cases, adding social factors even decreased model performance.

Furthermore, our cross-course analysis found no statistically significant evidence that the additional predictive value of social factors differs between Math and Portuguese.

Overall, our findings suggest that academic factors are more useful than the selected social factors in predicting student passing outcomes. However, this does not necessarily mean that students' social lives are unimportant to their academic success. Rather, the social factors included in our datasets do not provide statistically significant improvements in predictive performance beyond academic factors and demographic controls.

Since our datasets were collected in 2005–2006, they may not accurately reflect students' academic and social experiences today. Future research could use more up-to-date and diverse datasets and incorporate additional variables such as AI usage, social media usage, screen time, and mental health. Including these variables could provide a better understanding of how modern technology and changing social behaviors relate to students' academic performance.

Based on our findings, we recommend that schools and counselors:

- Prioritize academic indicators such as previous failures, study time, and absences when developing early-warning tools.
- Use social information as supplementary context for supportive conversations rather than as the primary basis for identifying at-risk students or making decisions.
- Validate any predictive tool on newer data and evaluate its fairness before using it to guide real-world interventions.

## 9. Limitations

The datasets come from two Portuguese schools and were collected in 2005–2006, limiting generalizability to other schools, countries, and time periods. Some social characteristics are self-reported and may be affected by reporting bias. The analysis is predictive and observational, so we cannot establish causal effects of social behavior on academic success.

The relatively small samples, particularly the number of failing students, limit precision. Student overlap is estimated using shared characteristics rather than unique student identifiers. The bootstrap intervals are based on fixed out-of-fold predictions, rather than refitting the models in every resample, and the intervals are not adjusted for multiple comparisons. The results should therefore be interpreted cautiously. External validation and further analysis are necessary.

## 10. Reproducing the Project

### Running the Notebook

1. Download this repository.
2. Obtain the Mathematics and Portuguese CSV files from the dataset source (https://archive.ics.uci.edu/dataset/320/student+performance) and place student-mat.csv and student-por.csv in the same directory as the notebook. The notebook is configured to read the original semicolon-separated (;) UCI files directly.
3. Open the notebook in Jupyter Notebook.
4. Restart the kernel and run all cells from top to bottom to reproduce the analysis, tables, and visualizations.

The cross-validation splits, decision tree, and bootstrap procedures use a fixed random seed of 42 for reproducibility.

## 11. Group Member Contributions

### Kyla Tsang

- Loaded and inspected the Mathematics and Portuguese datasets separately, checking for missing values and duplicate observations.
- Conducted feature engineering by creating a binary pass/fail target and organizing variables into three predictor sets (social, academic, and combined), with demographic controls.
- Developed preprocessing pipelines using standardization and one-hot encoding to prepare numerical and categorical features while preventing data leakage during cross-validation.
- Conducted exploratory data analysis to examine class imbalance and relationships between predictors and academic outcomes.
- Created visualizations, including pass/fail distribution charts, correlation bar charts, and pass-rate comparisons for categorical social factors.
- Checked the coding and fixed any errors. 


### Jessica Yang

- Established majority-class baselines for both datasets to provide a benchmark for model performance.
- Implemented Logistic Regression and Decision Tree models across all three predictor sets for both Mathematics and Portuguese using stratified 5-fold cross-validation.
- Evaluated model performance using accuracy, balanced accuracy, F1 score, and recall for failing students (class 0).
- Compared the performance of Logistic Regression and Decision Tree models against each other and the majority-class baseline to assess the predictive value of social life factors.

### Shared Contributions

- Computed paired bootstrap 95% confidence intervals to assess whether adding social life factors meaningfully improves model performance compared to using academic factors alone.
- Compared improvements in model performance between Mathematics and Portuguese using confidence intervals to determine whether the predictive value of social life factors differs across the two courses.


## 12. References

- Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*.
- UCI Machine Learning Repository. [Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance).
