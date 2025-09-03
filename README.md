## Titanic Passenger Survival Analysis

This project analyzes dataset from [Kaggle](https://www.kaggle.com/c/titanic)

---
## Project Structure
**data/** Titanic dataset (`train.csv`)

**src/** Python scripts (`Titanic_Analysis.py`)

**plots/** Folder for saved plots    

---
## Technologies Used
- Python   
- Pandas  
- Seaborn  
- Matplotlib  

---
## Plots
- Bar plots, count plots, boxplots were used to explore relationships.

- Survival rates are displayed in percentage for easier interpretation.

_Overall Survival Rate on the Titanic_
![](plots/overall_survival_rate.png)

_Survival Rate(%) by Gender_
![](plots/survival_rate_by_gender.png)

_Age Distribution by Survival Status_
![](plots/age_dist_by_survival.png)

_Fare Distribution by Survival Status_
![](plots/fare_dist_by_survival.png)

_Survival Count by Embarkation Port_
![](plots/survival_count_by_embark.png)

_Passenger Count Traveling Alone or With Family_
![](plots/pass_count_family_situation.png)

_Survival Rate(%) by Age Groups_
![](plots/survival_rate_by_age_groups.png)

_Gender + Class combination count analysis (e.g., 1st class female, 3rd class male, etc.)_
![](plots/survival_count_by_gender_and_class_comb.png)

_Gender + Class combination rate analysis (e.g., 1st class female, 3rd class male, etc.)_
![](plots/survival_rate_by_gender_and_class_comb.png)

_Gender-based survival rates(%) by port_
![](plots/survival_rate_by_embark_and_gender.png)

_Is there any difference in the survival of single people, small families, and large families?_
![](plots/survival_rate_by_total_family_situ.png)

_Fare Distribution by Class and Survival Status_
![](plots/fare_dist_by_class_and_survival.png)

_Survival Rate(%) by Passenger Title_
![](plots/survival_rate_by_title.png)

## Conclusion

The analysis shows that survival on the Titanic was influenced by factors such as:

- Gender (women survived more than men)  
- Embarkation Port (more people have survived from the Southampton port)
- Alone/With Family (number of deaths among solo travelers are more)
- Age Groups (children had higher survival)  
- Passenger class and gender (1st class female passengers had higher survival rates)  
- Gender-based (female passengers from the Cherbourg port had higher survival rates)
- Family size (small families had better survival rate)  
- Titles (Lady, Mrs, Miss, Master) were strongly correlated with survival 