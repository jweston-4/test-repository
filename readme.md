# College Football Offensive Modifications over the last Decade
Fuller Weston

## Introduction

Here I am introducting the topic of predicting and clustering data. This
study aims to analyze various pitch types, their characteristics, and
how they can be effectively categorized using machine leraning
techiques. The goral is to improve understanding of pitch dynamics and
enhance player performance through data-driven insights.

Background, motivation, and research objectives.

## Data

Sources, observations, and varibale definitions.

``` python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

football = pd.read_csv("~/Downloads/College_Football_Wrangling.csv", skiprows=1)

football["YDS"] = football["YDS"].str.replace(",", "").astype(int)

football["PASS_PERCENT"] = (
    football["PASS_PERCENT"].str.replace("%", "").astype(float)
)

football["RUN_PERCENT"] = (
    football["RUN_PERCENT"].str.replace("%", "").astype(float)
)

football.shape
football.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | UniversityName | Year | TeamID | CMP | ATT | YDS | CMPPercent | YPA | LNG | TD | INT | SACK | SYL | RTG | R_ATT | R_AVG | TOTAL_PLAYS | RUN_PERCENT | PASS_PERCENT |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | AirForce | 2010 | AirForce2010 | 88 | 168 | 1551 | 52.4 | 9.2 | 63 | 12 | 6 | 5 | -25 | 146.4 | 748 | 5.3 | 916 | 81.66 | 18.34 |
| 1 | AirForce | 2011 | AirForce2011 | 123 | 204 | 1821 | 60.3 | 8.9 | 55 | 16 | 8 | 10 | -64 | 153.3 | 723 | 5.7 | 927 | 77.99 | 22.01 |
| 2 | AirForce | 2012 | AirForce2012 | 83 | 151 | 1334 | 55.0 | 8.8 | 58 | 9 | 8 | 9 | -46 | 138.2 | 804 | 5.1 | 955 | 84.19 | 15.81 |
| 3 | AirForce | 2013 | AirForce2013 | 93 | 174 | 1259 | 53.4 | 7.2 | 71 | 8 | 4 | 9 | -79 | 124.8 | 637 | 4.9 | 811 | 78.55 | 21.45 |
| 4 | AirForce | 2014 | AirForce2014 | 117 | 206 | 1893 | 56.8 | 9.2 | 74 | 15 | 4 | 12 | -80 | 154.1 | 796 | 4.5 | 1002 | 79.44 | 20.56 |

</div>

``` python
football["TD_Rate"] = (
    football["TD"] / football["ATT"] * 100
)

football["INT_Rate"] = (
    football["INT"] / football["ATT"] * 100
)

football["YPA_Calculated"] = (
    football["YDS"] / football["ATT"]
)

football["Completion_Rate"] = (
    football["CMP"] / football["ATT"] * 100
)
```

``` python
teams = football[
    football["UniversityName"].isin(
        ["Alabama"]
    )
].copy()
```

``` python
sns.lineplot(
    data=teams,
    x="Year",
    y="Completion_Rate",
    hue="UniversityName",
    marker="o"
)

plt.title("Passing Completion Percentage, 2010-2020")
plt.xlabel("Year")
plt.ylabel("Completion Percentage")
plt.xticks(range(2010, 2021), rotation=45)
plt.show()
```

![](readme_files/figure-commonmark/cell-5-output-1.png)

``` python
sns.lineplot(
    data=teams,
    x="Year",
    y="PASS_PERCENT",
    hue="UniversityName",
    marker="o"
)

plt.title("Passing Play Percentage, 2010-2020")
plt.xlabel("Year")
plt.ylabel("Passing Play Percentage")
plt.show()
```

![](readme_files/figure-commonmark/cell-6-output-1.png)

``` python
yearly_stats = football.groupby(
    "Year", as_index=False
).agg({
    "ATT": "sum",
    "R_ATT": "sum",
    "CMP": "sum",
    "YDS": "sum"
})

yearly_stats["Passing_Percentage"] = (
    yearly_stats["ATT"] /
    (yearly_stats["ATT"] + yearly_stats["R_ATT"]) * 100
)

yearly_stats["Rushing_Percentage"] = (
    100 - yearly_stats["Passing_Percentage"]
)
```

``` python
yearly_long = yearly_stats.melt(
    id_vars="Year",
    value_vars=[
        "Passing_Percentage",
        "Rushing_Percentage"
    ],
    var_name="Play_Type",
    value_name="Percentage"
)
```

``` python
sns.lineplot(
    data=yearly_long,
    x="Year",
    y="Percentage",
    hue="Play_Type",
    marker="o"
)

plt.title("Evolution of College Football Offensive Strategy")
plt.xlabel("Year")
plt.ylabel("Percentage of Plays")
plt.show()
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

## Methods

Data Cleaning and Preprocessing (Data types, missing values,
inconsistencies and feature engineering). Exploratory Data
Analysis(Quiestion 1…).

## Results and Discussion

Major findings and their implications.

## Conclusion

## Question 1: How did the useage of the pass increase and overall success rate between 2010-2020?

## Question 2: How did Alabama’s passing offense progress in utilization, efficiency, and success between 2010-2020?

## Question 3: Passing frequency and efficiency

``` python
sns.regplot(
    data=football,
    x="PASS_PERCENT",
    y="RTG",
    scatter_kws={"alpha": 0.3}
)

plt.title("Passing Frequency vs. Passer Rating")
plt.xlabel("Passing Play Percentage")
plt.ylabel("Passer Rating")
plt.show()
```

![](readme_files/figure-commonmark/cell-10-output-1.png)

``` python
football[
    ["PASS_PERCENT", "CMPPercent", "YPA_Calculated", "RTG"]
].corr()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                | PASS_PERCENT | CMPPercent | YPA_Calculated | RTG       |
|----------------|--------------|------------|----------------|-----------|
| PASS_PERCENT   | 1.000000     | 0.362311   | -0.199051      | -0.010690 |
| CMPPercent     | 0.362311     | 1.000000   | 0.515175       | 0.734193  |
| YPA_Calculated | -0.199051    | 0.515175   | 1.000000       | 0.908366  |
| RTG            | -0.010690    | 0.734193   | 0.908366       | 1.000000  |

</div>

``` python
sns.heatmap(
    football[
        ["PASS_PERCENT", "CMPPercent",
         "YPA_Calculated", "RTG"]
    ].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Between Passing Statistics")
plt.show()
```

![](readme_files/figure-commonmark/cell-12-output-1.png)

## Question 4: Most efficient universities

``` python
team_stats = football.groupby(
    "UniversityName", as_index=False
).agg({
    "Year": "count",
    "YDS": "sum",
    "ATT": "sum",
    "CMP": "sum",
    "TD": "sum",
    "INT": "sum"
})

team_stats = team_stats[team_stats["Year"] == 11].copy()

team_stats["Yards_Per_Attempt"] = (
    team_stats["YDS"] / team_stats["ATT"]
)

top_teams = team_stats.sort_values(
    "Yards_Per_Attempt",
    ascending=False
).head(10)
```

``` python
sns.barplot(
    data=top_teams,
    x="Yards_Per_Attempt",
    y="UniversityName",
    color="steelblue"
)

plt.title("Top 10 Universities by Yards Per Attempt")
plt.xlabel("Yards Per Attempt")
plt.ylabel("University")
plt.show()
```

![](readme_files/figure-commonmark/cell-14-output-1.png)

## Question 5: Touchdown-to-interception ratio

``` python
team_stats["TD_INT_Ratio"] = (
    team_stats["TD"] / team_stats["INT"]
)

top_ratio = team_stats.sort_values(
    "TD_INT_Ratio",
    ascending=False
).head(10)
```

``` python
sns.barplot(
    data=top_ratio,
    x="TD_INT_Ratio",
    y="UniversityName",
    color="steelblue"
)

plt.title("Top 10 Universities by TD/INT Ratio")
plt.xlabel("Touchdown-to-Interception Ratio")
plt.ylabel("University")
plt.show()
```

![](readme_files/figure-commonmark/cell-16-output-1.png)
