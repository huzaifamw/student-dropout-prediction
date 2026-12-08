# Student Dropout Prediction Project Plan

## 1. Project Title
Student Academic Performance Analysis and Dropout Prediction Using Machine Learning

## 2. Problem Statement

Student dropout represents a significant challenge for higher education institutions, affecting both institutional resources and student outcomes. This project develops a machine learning system to identify students at high risk of dropout based on their academic performance, demographic characteristics, and engagement patterns. Early identification enables universities to implement targeted intervention strategies—such as academic support, counseling services, and financial assistance—to improve student retention and graduation rates.

## 3. Dataset Overview

- **Number of Students:** 100,000
- **Number of Features:** 34 (33 predictor variables + 1 target variable)
- **Target Variable:** `dropout` (binary: 0 = student remained enrolled, 1 = student dropped out)
- **Class Distribution:**
  - Students who remained enrolled: 67,996 (68.0%)
  - Students who dropped out: 32,004 (32.0%)
- **Balance Status:** Moderately imbalanced (2.1:1 ratio)
- **Missing Values:** None
- **Duplicate Records:** None

## 4. Prediction Problem

**When:** We are making predictions during students' academic journey using all data available up to their current semester. This represents a mid-program risk assessment scenario.

**What:** We are predicting a binary outcome—whether a student will eventually drop out (1) or remain enrolled/graduate (0). The model outputs both a class prediction and a probability score (0-100% dropout risk).

**Who will use this:** University administrators, academic advisors, student success coordinators, and retention program managers.

**Why it matters:** Early identification of at-risk students enables proactive intervention before students disengage completely. This can improve retention rates, reduce educational inequality, optimize support resource allocation, and help more students complete their degrees successfully.

## 5. Features by Category

### Demographic Features (8 features)
`age`, `gender`, `nationality`, `first_generation`, `disability_status`, `family_income_level`, `scholarship_holder`, `international_student`

**Why these matter:** Demographic factors may reflect differences in students' financial resources, educational opportunities, family responsibilities, and access to support systems, which can be associated with dropout risk. However, these relationships are correlational, not causal, and demographic features must be handled carefully to avoid perpetuating bias or creating unfair predictions.

### Academic Background (4 features)
`admission_grade`, `previous_qualification_grade`, `course_type`, `study_mode`

**Why these matter:** Previous academic performance indicates a student's preparation and readiness for higher education. Students with lower prior achievement may require additional academic support. Course difficulty and study mode (full-time vs. part-time vs. online) may also affect dropout risk.

### Financial & Work Factors (3 features)
`tuition_up_to_date`, `part_time_job`, `weekly_work_hours`

**Why these matter:** Financial difficulties, unpaid tuition, and work responsibilities reduce the time and resources students have available for studying, potentially increasing dropout risk. Financial stress is a well-documented factor in student attrition.

### Academic Performance (10 features)
`semester`, `units_enrolled`, `units_passed`, `units_failed`, `gpa_semester_1`, `gpa_semester_2`, `attendance_rate`, `assignments_submitted_rate`, `missed_deadlines`

**Why these matter:** Current grades, attendance, failed courses, and missed assignments provide direct evidence of academic progress and struggles, making them strong indicators of dropout risk. These are typically the most predictive features in retention models.

### Engagement Indicators (3 features)
`library_visits_per_month`, `lms_logins_per_week`, `extracurricular_activities`

**Why these matter:** Regular library visits, LMS activity, and extracurricular participation may indicate student involvement and connection with the academic environment. Research suggests that engaged students are less likely to drop out. Lower engagement may signal disengagement or difficulty.

### Wellbeing Indicators (5 features)
`stress_level`, `mental_health_support`, `satisfaction_score`, `commute_time_mins`, `sleep_hours`

**Why these matter:** High stress, poor sleep, long commutes, and low satisfaction can negatively affect concentration, motivation, and academic performance. Mental health challenges are increasingly recognized as significant factors in student retention. Access to mental health support may help students manage these challenges.

## 6. Data Leakage Concerns

**Potentially risky features:**

1. **`gpa_semester_2`**: May not be available early in the academic timeline and could reveal outcomes close to or after dropout events.

2. **`units_passed` / `units_failed`**: These cumulative metrics may include information from semesters that occur after the intended prediction point, depending on when each student's dropout is recorded.

3. **`tuition_up_to_date`**: If this status is recorded after a student has already dropped out, it may indirectly encode the target variable.

4. **`attendance_rate` / `assignments_submitted_rate`**: Cumulative metrics that may include the dropout period itself, particularly if dropout timing is unclear in the dataset.

**How we'll handle it:**

Since the dataset does not explicitly indicate when each dropout occurred, we will adopt a **pragmatic approach**:
- Use all available features for model training, acknowledging this represents prediction during the academic journey
- Conduct feature importance analysis to understand which factors are most predictive
- Clearly document that predictions use "current performance" rather than "admission-only" data
- In our limitations section, acknowledge that some features may contain information about events close to dropout
- For a production system, we would recommend collecting data with explicit time stamps to enable true early prediction

## 7. Expected Challenges

1. **Imbalanced Data (68%-32% split):** The model may achieve high accuracy by predominantly predicting the majority class (students who stay) while failing to identify students at risk of dropping out—the very outcome we care most about. We will address this using appropriate evaluation metrics (precision, recall, F1-score), class weighting, and potentially resampling techniques.

2. **Feature Selection & Multicollinearity:** With 33 predictor variables, some features may be redundant or highly correlated (e.g., `gpa_semester_1` and `units_passed`). We will conduct correlation analysis and potentially use feature selection techniques to identify the most informative predictors.

3. **Model Evaluation & Metric Selection:** Accuracy alone is insufficient for imbalanced classification. We must prioritize metrics that reflect the model's ability to identify at-risk students (recall/sensitivity) while maintaining reasonable precision to avoid alert fatigue from too many false positives.

4. **Interpretability vs. Performance Trade-off:** While complex models (e.g., XGBoost) may achieve higher predictive performance, simpler models (e.g., Logistic Regression) are easier to interpret and explain to non-technical stakeholders. We will balance these considerations and use SHAP values for model explainability.

5. **Temporal Ambiguity in Target Variable:** The dataset does not specify when dropout occurred relative to the recorded features, making it difficult to definitively avoid data leakage. We will document this limitation and frame predictions as "current risk assessment" rather than "early prediction at admission."

## 8. Success Criteria

This project will be considered successful if it achieves the following outcomes:

**Technical Outcomes:**
- A complete, reproducible data science pipeline from EDA through model evaluation
- Multiple trained classification models with documented performance metrics
- Clear identification of the most predictive features using statistical analysis and SHAP values
- Appropriate handling of imbalanced data with justification for chosen techniques
- Professional visualizations and statistical analyses with clear interpretations

**Learning Outcomes:**
- Demonstrated practical skills in Python, pandas, scikit-learn, and visualization libraries
- Understanding of EDA, statistical hypothesis testing, and feature engineering
- Ability to train, evaluate, and compare machine learning models
- Understanding of classification metrics, confusion matrices, and ROC curves
- Experience with model explainability using SHAP

**Model Performance Goals:**
- Recall ≥ 70% for dropout class (successfully identify at least 70% of at-risk students)
- Precision ≥ 60% for dropout class (minimize false alarms)
- ROC-AUC ≥ 0.75 (demonstrate meaningful discriminative ability)
- Outperform a naive baseline (always predicting majority class)

**Professional Standards:**
- Well-documented Jupyter notebook with clear explanations and interpretations
- Honest discussion of limitations, assumptions, and potential biases
- Actionable recommendations for university stakeholders
- Project suitable for inclusion in a data science portfolio and discussion in technical interviews


## 9. Project Phases and Timeline

### Phase 1: Data Understanding & Validation ✓
- Dataset inspection and quality assessment
- Initial exploration of features and target distribution
- Data leakage analysis and prediction problem definition

### Phase 2: Data Cleaning & Preprocessing (Next)
- Handle missing values (if any arise during deeper analysis)
- Encode categorical variables (gender, nationality, course_type, etc.)
- Scale numerical features where appropriate
- Create train/test split with stratification

### Phase 3: Exploratory Data Analysis (EDA)
- Univariate analysis of all features
- Bivariate analysis (feature relationships with dropout)
- Visualization of key patterns and distributions
- Correlation analysis

### Phase 4: Statistical Analysis
- Hypothesis testing (t-tests, chi-square tests)
- Statistical significance of feature-target relationships
- Confidence intervals for key metrics
- Document findings with proper interpretation

### Phase 5: Feature Engineering
- Create derived features if warranted by EDA insights
- Feature selection based on statistical analysis
- Document rationale for engineered features

### Phase 6: Model Development
- Establish baseline model
- Train multiple classification algorithms (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- Use cross-validation for robust evaluation
- Implement class balancing techniques

### Phase 7: Model Evaluation & Comparison
- Comprehensive evaluation using multiple metrics
- Confusion matrices and ROC curves
- Model comparison table
- Selection of final model with justification

### Phase 8: Model Explainability
- SHAP value analysis for feature importance
- Individual prediction explanations
- Global model behavior analysis

### Phase 9: Findings & Recommendations
- Summary of key insights
- Model limitations and assumptions
- Actionable recommendations for stakeholders
- Future improvement suggestions

---

**Document Version:** 1.0  
**Last Updated:** [Current Date]  
**Author:** [Your Name]
