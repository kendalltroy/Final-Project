# Final-Project
# US Diabetes Trend Analysis (2000-2024)
This is a program that uses Python to analyze and explore 25 years of CDC Diabetes Surveillance data to understand variable relationships and trends throughout the years. Specifically, the analysis looks at: education levels, sex, and age groups. 

# Research Questions:
Q1 – National trend. Are diabetes rates climbing, or are we finally doing something right?
Q2 – Education. How do rates differ by education level?
Q3 – Sex. How do rates differ between men and women?
Q4 – Age groups. How do rates differ by age group (18–44, 45–64, 65–74, 75+)?
Q5 – Interaction. How does education combine with age to shape the overall burden?

Lastly, NLTK tokenization, keyword frequency, and a sentiment analysis is performed on the written findings.

# Data Sources:
All data is from the CDC US Diabetes Surveillance System and Diabetes Atlas:
DiabetesAtlas_NationalData.csv – National age prevalance, 2000–2024
DiabetesAtlas_NationalDataAge.csv – Number of cases by age group (18–44, 45–64, 65–74, 75+)
DiabetesAtlas_LineChartDataEducation.csv – Diagnosed diabetes by education level (< HS, HS, > HS)
DiabetesAtlas_LineChartDataSex.csv – Cases by sex (Male, Female)
DiabetesAtlas_LineChartDataRace_ethnicity.csv – Cases by race/ethnicity (reference data)
DiabetesAtlas_StratificationsData.csv – Combined groupings (reference data)

# Requirements:
Python 3.13
Packages: numpy, pandas, matplotlib, scipy, seaborn, nltk
**install everything with pip

# How to Run:
run Code.py
The program will:
1. load the 4 primary datasets
2. analyze data to answer each question
3. save figures in the project root
4. print NLTK report
5. Open figures automatically

# Visualizations:
1. fig1_national_trend.png: national rate with confidence interval, fitted trend line, and bars showing year over year change
2. fig2_education.png: education trend lines (compares those with education above high school and below high school)
3. fig3_sex.png: trends in males vs females
4. fig4_age_groups.png: Trends in each age group
5. fig5_dashboard_overview.png: dashboard comparing questions 1-4
6. fig6_seaborn_heatmap.png: relationship between prevalance in education and age
7. fig7_nltk_keywords.png: top 12 keywords from final findings

# Notes:
All percentages were previously age-adjusted by the CDC 
Figures are saved at 150 DPI and tight layouts to be suitable for being shown in the written report/presentation
