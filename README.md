# Student Academic Performance Analysis and Dropout Prediction

A comprehensive data science project analyzing factors associated with student dropout and building machine learning models for early identification of at-risk students.

---

## 📋 Project Overview

**Objective:** Develop a machine learning system to predict student dropout risk based on academic performance, demographic characteristics, financial factors, and behavioral indicators.

**Dataset:** 100,000 students with 34 features including demographics, academic performance, engagement metrics, and wellbeing indicators.

**Target Variable:** Binary classification (0 = Student remained enrolled, 1 = Student dropped out)

**Class Distribution:** 
- Students who stayed: 67,996 (68%)
- Students who dropped out: 32,004 (32%)
- Moderately imbalanced dataset (2.1:1 ratio)

---

## 🎯 Key Findings

### Most Important Predictors (Ranked by Impact):

1. **Missed Deadlines** (83.5% higher for dropout students)
   - Strongest behavioral indicator of disengagement
   - Students who drop out miss almost DOUBLE the number of deadlines
   
2. **Tuition Payment Status** (54.3% higher dropout rate when behind)
   - Students behind on tuition: 44.22% dropout rate
   - Students with tuition up-to-date: 28.65% dropout rate
   - Financial stress is a major dropout factor
   
3. **GPA Semester 1** (33% lower for dropout students)
   - Students who stayed: 2.88 GPA average
   - Students who dropped out: 1.91 GPA average
   - Academic struggle is a clear warning sign
   
4. **Attendance Rate** (13.5% lower for dropout students)
   - Consistent attendance correlates with retention
   - Very low attendance (<20%) strongly predicts dropout

5. **Study Mode** (4.45% difference)
   - Part-time students: 33.67% dropout rate (highest)
   - Online students: 29.21% dropout rate (lowest)

### Weak Predictors:
- **Gender:** 1.5% difference (minimal impact)
- **Course Type:** 0.56% difference (almost no impact)
- **Conclusion:** Behavioral and academic factors matter significantly more than demographics

---

## 🤖 Machine Learning Results

### Models Evaluated:
1. **Logistic Regression** (Selected Model) ⭐
2. Decision Tree
3. Random Forest

### Model Comparison:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 81.85% | 67.89% | **82.13%** | 74.34% | **0.9010** |
| Decision Tree | 78.39% | 63.19% | 77.78% | 69.73% | 0.8527 |
| Random Forest | **82.36%** | **70.33%** | 77.61% | 73.79% | 0.8941 |

### Final Model Performance (Logistic Regression):
- **Accuracy:** 81.85% (13.85 percentage points above baseline)
- **Recall:** 82.13% (catches 82% of at-risk students)
- **Precision:** 67.89%
- **F1-Score:** 0.7434
- **ROC-AUC:** 0.9010 (excellent discriminative ability)

### Model Selection Rationale:
Logistic Regression was selected over Random Forest despite slightly lower accuracy because:
- **Higher recall (82.13% vs 77.61%)** - Identifies approximately **289 more at-risk students**
- **Best ROC-AUC score (0.9010)** - Superior overall discriminative performance
- **Simpler and more interpretable** - Easy to explain to non-technical stakeholders
- For intervention systems, catching at-risk students is the priority over minimizing false positives

**Key Insight:** Missing a student who needs help is more costly than a false alarm in an educational intervention system.

---

## 📊 Project Structure

```
student-dropout-prediction/
│
├── data/
│   └── student_dropout_risk_2026.csv
│
├── 02_exploratory_data_analysis.ipynb
├── 03_model_building.ipynb
│
├── inspect_data.py
├── project_plan.md
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies Used

- **Python 3.x**
- **Data Analysis:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Statistical Analysis:** scipy
- **Machine Learning:** scikit-learn
- **Development Environment:** Jupyter Notebook

---

## 📈 Methodology

### 1. Exploratory Data Analysis
- Dataset inspection and quality assessment
- Target variable distribution analysis
- Univariate analysis (categorical and numerical features)
- Bivariate analysis (feature relationships with dropout)
- Correlation analysis and heatmap visualization
- Statistical summaries and interpretations

### 2. Data Preprocessing
- Removed identifier columns (person_id)
- Categorical encoding using Label Encoding
- Feature scaling using StandardScaler
- Train-test split (80-20, stratified sampling)
- Handled class imbalance using class weights

### 3. Model Development
- Baseline model: Logistic Regression
- Tree-based models: Decision Tree, Random Forest
- Applied class balancing techniques
- Hyperparameter tuning (max_depth, n_estimators)

### 4. Model Evaluation
- Comprehensive metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion matrix analysis
- ROC curve visualization
- Feature importance extraction and analysis
- Model comparison and selection with justification

---

## 💡 Recommendations for Universities

### 1. Early Warning System Implementation
- **Monitor missed deadlines:** Flag students who miss 3+ assignments
- **Track attendance patterns:** Automated alerts for attendance < 60%
- **GPA monitoring:** Mandatory intervention for GPA < 2.0
- **Real-time dashboard:** Visualize at-risk student cohorts

### 2. Financial Support Programs
- **Proactive outreach:** Contact students behind on tuition within 48 hours
- **Emergency financial aid:** Quick-access fund for urgent situations
- **Work-study programs:** On-campus employment opportunities
- **Scholarship programs:** Merit and need-based aid for at-risk students

### 3. Academic Intervention Services
- **Mandatory tutoring:** For students with GPA < 2.0
- **Academic advising:** One-on-one mentoring for struggling students
- **Study skills workshops:** Time management and organization training
- **Peer support programs:** Student-to-student mentoring

### 4. Resource Allocation Strategy
- **Focus on behavior and finance:** 80% of intervention resources
- **Less emphasis on demographics:** 20% for demographic-specific programs
- **Data-driven deployment:** Prioritize high-impact interventions
- **Regular model retraining:** Update predictions each semester

---

## ⚠️ Limitations

1. **Temporal Ambiguity:** Dataset does not specify when dropout occurred relative to recorded features, making it difficult to definitively avoid data leakage
2. **Potential Data Leakage:** Some features (e.g., gpa_semester_2, cumulative attendance) may contain information from periods close to or including the dropout event
3. **Causation vs Correlation:** Analysis identifies relationships but cannot prove causation; observational data cannot establish causal mechanisms
4. **Generalizability:** Model trained on a single dataset; requires validation on data from other institutions before deployment
5. **Missing Context:** Lack of information about specific intervention programs or institutional support structures
6. **Class Imbalance:** While addressed through class weights, the 2.1:1 ratio may still impact minority class predictions

---

## 🚀 Future Work

1. **Statistical Testing:** Add t-tests, chi-square tests, and ANOVA to prove statistical significance of relationships
2. **Time-Series Analysis:** Collect semester-by-semester progression data for temporal modeling
3. **Advanced Models:** Experiment with XGBoost, Gradient Boosting, and Neural Networks
4. **Explainable AI:** Implement SHAP values for detailed model interpretability
5. **Web Application:** Deploy model as interactive web app for real-time predictions
6. **A/B Testing:** Conduct controlled experiments on intervention effectiveness
7. **External Validation:** Test model on datasets from other universities
8. **Feature Engineering:** Create interaction terms and polynomial features
9. **Ensemble Methods:** Combine multiple models for improved performance
10. **Longitudinal Study:** Track intervention outcomes over multiple years

---

## 📦 Installation and Usage

### Prerequisites
- Python 3.8 or higher
- Jupyter Notebook
- pip package manager

### Installation Steps

```bash
# Clone the repository
git clone https://github.com/huzaifamw/student-dropout-prediction.git

# Navigate to project directory
cd student-dropout-prediction

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook
```

### Running the Analysis

1. **Data Inspection:**
   ```bash
   python inspect_data.py
   ```

2. **Exploratory Data Analysis:**
   - Open `02_exploratory_data_analysis.ipynb`
   - Run all cells sequentially
   - Review visualizations and interpretations

3. **Model Building:**
   - Open `03_model_building.ipynb`
   - Run all cells sequentially
   - Review model comparison and results

---

## 📧 Contact

**Muhammad Huzaifa Waheed**
- 📧 Email: whuzaifa64@gmail.com
- 💼 LinkedIn: [Muhammad Huzaifa Waheed](https://www.linkedin.com/in/muhammad-huzaifa-waheed-992561426/)
- 🐙 GitHub: [@huzaifamw](https://github.com/huzaifamw)

---

## 📄 License

This project is for educational and portfolio purposes.

---

## 🙏 Acknowledgments

- **Google Data Analytics Professional Certificate** for foundational data science skills
- **Academic retention research** for domain knowledge and best practices
- **Open-source community** for excellent Python libraries and tools

---

## 📝 Project Status

✅ **Completed:** December 2026

**Current Status:** Ready for deployment and further research

---

*This project demonstrates end-to-end data science workflow including problem definition, exploratory data analysis, feature engineering, machine learning model development, evaluation, and actionable recommendations.*
