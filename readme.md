# The Evolution of College Football Offenses, 2010-2020
Fuller Weston

## Introduction

Background, motivation, and research objectives. The purpose of this
project is to examine how college football offenses changed between 2010
and 2020, with a particular focus and interest on the passing game. I
wanted to see whether teams began passing more frequently throughout the
2010s, whether passing efficiency improved, and which universities were
most successful through the air. I also wanted to take a closer look at
Alabama’s offensive progression in particular throughout this period.

## Data

Sources, observations, and varibale definitions. The dataset contains
1,372 team-season observations from 129 FBS universities and 19 original
variables. According to the source of the CSV, the statistics were
compiled from ESPN. The data includes passing attempts, completions,
yards, touchdowns, interceptions, passer ratings, rushing attempts, and
the percentage of plays devoted to each offensive strategy. I believe
there might be some teams and seasons missing from the original
compilation.

## Methods

Data Cleaning and Preprocessing (Data types, missing values,
inconsistencies and feature engineering). I first imported Pandas,
Seaborn, and Matplotlib to manipulate the data and create visualizations
after reorganizing the data. I skipped the first row because it contains
a description of the dataset rather than the column names. I also
removed commas and percentage signs from the relevant columns and
converted them to strictly numerical data types so that they could be
used in calculations.

``` python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

football = pd.read_csv("~/Downloads/College_Football_Wrangling.csv", skiprows=1)

football["YDS"] = football["YDS"].str.replace(",", "").astype(int)

football["PASS_PERCENT"] = football["PASS_PERCENT"].str.replace("%", "").astype(float)

football["RUN_PERCENT"] = (
    football["RUN_PERCENT"].str.replace("%", "").astype(float)
)

print(football.shape)
football.head()
```

    (1372, 19)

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
# I wanted to check for missing values and any duplicates to see if additional cleaning was necessary.
print(football.isna().sum())
print("Duplicate team-seasons:", football.duplicated(["UniversityName", "Year"]).sum())
```

    UniversityName    0
    Year              0
    TeamID            0
    CMP               0
    ATT               0
    YDS               0
    CMPPercent        0
    YPA               0
    LNG               0
    TD                0
    INT               0
    SACK              0
    SYL               0
    RTG               0
    R_ATT             0
    R_AVG             0
    TOTAL_PLAYS       0
    RUN_PERCENT       0
    PASS_PERCENT      0
    dtype: int64
    Duplicate team-seasons: 0

Thankfully and luckily, the dataset had no missing values or duplicate
records.

``` python
football["TD_Rate"] = football["TD"] / football["ATT"] * 100

football["INT_Rate"] = football["INT"] / football["ATT"] * 100

football["YPA_Calculated"] = football["YDS"] / football["ATT"]

football["Completion_Rate"] = football["CMP"] / football["ATT"] * 100
```

I created four new variables to more appropriately measure passing
efficiency. Touchdown and interception rates show how often a pass
attempt results in either outcome. I also recalculated yards per attempt
and completion percentage from the original totals because some of the
reported yards-per-attempt values unfortunately did not match the totals
given.

## Exploratory Data Analysis

## Question 1: How did the use and efficiency of the passing game change between 2010 and 2020?

Here I grouped the data by year and summed the passing attempts, rushing
attempts, completions, and passing yards for all teams. This allowed me
to calculate the overall percentage of passing and rushing plays for
each season rather than simply averaging team percentages.

``` python
yearly_stats = football.groupby(
    "Year", as_index = False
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
# I used the "melt()" to reshape the data from wide to long.  This puts passing and rushing percentages in the same column, allowing me to show both offensive strategies on one graph.
yearly_long = yearly_stats.melt(
    id_vars = "Year",
    value_vars = [
        "Passing_Percentage",
        "Rushing_Percentage"
    ],
    var_name = "Play_Type",
    value_name = "Percentage"
)
```

``` python
# I created a line graph to compare the use of passing and rushing plays over time and showcase any noticeable changes in offensive strategy.
sns.lineplot(
    data = yearly_long,
    x = "Year",
    y = "Percentage",
    hue = "Play_Type",
    marker = "o"
)

plt.title("Evolution of College Football Offensive Strategy")
plt.xlabel("Year")
plt.ylabel("Percentage of Plays")
plt.show()
```

![](readme_files/figure-commonmark/cell-7-output-1.png)

The percentage of passing plays surprisingly remained relatively
consistent, only increasing from 44.89% in 2010 to 45.13% in 2020.
Rushing remained the more frequently used strategy throughout the
period.

``` python
# To examine passing efficiency, I calculated the overall completion percentage and yards per attempt for each year using the aggregated totals.
yearly_stats["Completion_Rate"] = yearly_stats["CMP"] / yearly_stats["ATT"] * 100
yearly_stats["Yards_Per_Attempt"] = yearly_stats["YDS"] / yearly_stats["ATT"]

sns.lineplot(data = yearly_stats, x = "Year", y = "Completion_Rate", marker = "o")
plt.title("College Football Completion Percentage, 2010-2020")
plt.ylabel("Completion Percentage")
plt.show()

yearly_stats[["Year", "Completion_Rate", "Yards_Per_Attempt"]].round(2)
```

![](readme_files/figure-commonmark/cell-8-output-1.png)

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

|     | Year | Completion_Rate | Yards_Per_Attempt |
|-----|------|-----------------|-------------------|
| 0   | 2010 | 59.73           | 7.20              |
| 1   | 2011 | 60.46           | 7.24              |
| 2   | 2012 | 60.39           | 7.28              |
| 3   | 2013 | 59.80           | 7.29              |
| 4   | 2014 | 59.05           | 7.19              |
| 5   | 2015 | 58.81           | 7.28              |
| 6   | 2016 | 58.99           | 7.39              |
| 7   | 2017 | 59.18           | 7.39              |
| 8   | 2018 | 59.84           | 7.41              |
| 9   | 2019 | 60.62           | 7.53              |
| 10  | 2020 | 61.15           | 7.43              |

</div>

Completion percentage did increase slightly from 59.73% to 61.15%, while
yards per attempt also increased slightly from 7.20 to 7.43. This
suggests that passing efficiency improved some even with the frequency
of passing remaining relatively stable.

## Question 2: How did Alabama’s passing offense progress in utilization, efficiency, and success between 2010 and 2020?

``` python
# I filtered the dataset to isolate just Alabama's offensive statistics, allowing me to examine the progression of one university.
teams = football[football["UniversityName"] == "Alabama"].copy()
```

``` python
# I created a line graph to examine Alabama's completion percentage and see whether its passing accuracy improved over time.
sns.lineplot(
    data = teams,
    x = "Year",
    y = "Completion_Rate",
    hue = "UniversityName",
    marker = "o"
)

plt.title("Passing Completion Percentage, 2010-2020")
plt.xlabel("Year")
plt.ylabel("Completion Percentage")
plt.xticks(range(2010, 2021), rotation=45)
plt.show()
```

![](readme_files/figure-commonmark/cell-10-output-1.png)

Alabama’s completion percentage increase almost 10% from 69.9% in 2010
to 76.2% in 2020. The most noticeable improvement occurred after 2017,
when the completion percentage was at an all-time low of 61.4%. I
beleive they won a Championship in that year on a pass play despite the
drop in completion percentage.

``` python
# I then graphed the percentage of passing plays to see exactly where Alabama began passing more often.
sns.lineplot(
    data = teams,
    x = "Year",
    y = "PASS_PERCENT",
    hue = "UniversityName",
    marker = "o"
)

plt.title("Passing Play Percentage, 2010-2020")
plt.xlabel("Year")
plt.ylabel("Passing Play Percentage")
plt.show()
```

![](readme_files/figure-commonmark/cell-11-output-1.png)

Passing attempts accounted for only 35.17% of Alabama’s offensive plays
in 2017 and jumped to almost half at 47.12% in 2020. This indicates a
dramatic shift toward a more balanced offensive approach during the
latter part of the decade.

``` python
# To further evaluate passing efficiency, I plotted Alabama's calculated yards per attempt and along with its annual passing statistics.
sns.lineplot(data = teams, x = "Year", y = "YPA_Calculated", marker = "o")
plt.title("Alabama Passing Yards Per Attempt, 2010-2020")
plt.ylabel("Yards Per Attempt")
plt.show()

teams[["Year", "TD_Rate", "INT_Rate", "RTG"]].round(2)
```

![](readme_files/figure-commonmark/cell-12-output-1.png)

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

|     | Year | TD_Rate | INT_Rate | RTG   |
|-----|------|---------|----------|-------|
| 22  | 2010 | 6.63    | 1.38     | 167.8 |
| 23  | 2011 | 4.48    | 2.24     | 142.5 |
| 24  | 2012 | 9.45    | 0.91     | 174.3 |
| 25  | 2013 | 8.22    | 1.92     | 164.5 |
| 26  | 2014 | 7.10    | 2.22     | 155.7 |
| 27  | 2015 | 4.93    | 2.24     | 143.5 |
| 28  | 2016 | 6.24    | 2.16     | 143.3 |
| 29  | 2017 | 8.43    | 0.90     | 156.0 |
| 30  | 2018 | 11.87   | 1.83     | 197.3 |
| 31  | 2019 | 12.07   | 1.48     | 199.6 |
| 32  | 2020 | 9.88    | 0.94     | 191.0 |

</div>

Alabama improved from 9.38 yards per attempt in 2010 to 10.96 in 2020,
with its passer rating increasing from 167.8 to 191.0, meaning the
quarterback was becoming more accurate. Together, these results show
that Alabama became more effective at passing while then also relying on
it more frequently. That brought me to my next question in \## 3.

## Question 3: Is passing frequency associated with passing efficiency?

``` python
# I created a scatterplot with a regression line to examine the relationship between the percentage of passing plays and passer rating.  Each observation represents each university in a particular season.
sns.regplot(
    data = football,
    x = "PASS_PERCENT",
    y = "RTG",
    scatter_kws = {"alpha": 0.3}
)

plt.title("Passing Frequency vs. Passer Rating")
plt.xlabel("Passing Play Percentage")
plt.ylabel("Passer Rating")
plt.show()
```

![](readme_files/figure-commonmark/cell-13-output-1.png)

``` python
# I calculated a correlation to measure the strength and direction of the linear relationships between passing frequency, completion percentage, yards per attempt, and passer rating.
correlations = football[["PASS_PERCENT", "Completion_Rate", "YPA_Calculated", "RTG"]].corr()
correlations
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

|                 | PASS_PERCENT | Completion_Rate | YPA_Calculated | RTG       |
|-----------------|--------------|-----------------|----------------|-----------|
| PASS_PERCENT    | 1.000000     | 0.362490        | -0.199051      | -0.010690 |
| Completion_Rate | 0.362490     | 1.000000        | 0.515112       | 0.734211  |
| YPA_Calculated  | -0.199051    | 0.515112        | 1.000000       | 0.908366  |
| RTG             | -0.010690    | 0.734211        | 0.908366       | 1.000000  |

</div>

``` python
# I displayed those same correlations using a heatmap to make the positive and negative relationships easier to identify visually.
sns.heatmap(correlations, annot = True, cmap = "coolwarm")

plt.title("Correlation Between Passing Statistics")
plt.show()
```

![](readme_files/figure-commonmark/cell-15-output-1.png)

I found that passing frequency had a correlation of -0.011 with passer
rating, indicating pretty much zero linear relationship between the two.
It did however have a positive correlation with completion percentage
(0.362) and a negative correlation with yards per attempt (-0.199).
These results show that passing more often does not necessarily mean a
team is more efficient, accuracy of a quarterback would be a better
measure of efficiency here. These correlations clearly do not show
causation.

## Question 4: Which universities had the most efficient passing offenses between 2010 and 2020?

``` python
# I grouped the data by university and summed the passing statistics across all seasons.  I then divided total passing yards by total passing attempts and sorted the results to identify the ten highest-ranked universities.
team_stats = football.groupby(
    "UniversityName", as_index = False
).agg({
    "Year": "count",
    "YDS": "sum",
    "ATT": "sum",
    "CMP": "sum",
    "TD": "sum",
    "INT": "sum"
})

team_stats = team_stats[team_stats["Year"] == 11].copy()

team_stats["Yards_Per_Attempt"] = team_stats["YDS"] / team_stats["ATT"]

top_teams = team_stats.sort_values(
    "Yards_Per_Attempt",
    ascending=False
).head(10)
```

``` python
# I created a horizontal bar graph to compare the top ten universities based on their overall yards per passing attempt.
sns.barplot(
    data = top_teams,
    x = "Yards_Per_Attempt",
    y = "UniversityName",
    color = "steelblue"
)

plt.title("Top 10 Universities by Yards Per Attempt")
plt.xlabel("Yards Per Attempt")
plt.ylabel("University")
plt.show()
```

![](readme_files/figure-commonmark/cell-17-output-1.png)

Interestingly, Air Force ranked first at 9.57 yards per attempt,
followed by Alabama at 9.15 and Navy at 9.05. I would assume these two
run heavy teams, Air Force and Navy who rarely ever pass the ball, go
for a larger gain more oftern when they do decide to pass, or attempt a
trick play leaving a man open further down the field than slants or
checkdowns. This shows that a team does not necessarily need to pass
frequently to generate substantial yardage per attempt.

## Question 5: Which universities were most successful at generating passing touchdowns while limiting interceptions?

I used the aggregated data from Question 4 to then create a
touchdown-to-interception ratio. This will measure how many passing
touchdowns a university recorded for every interception thrown. I then
sorted the universities by this ratio.

``` python
team_stats["TD_INT_Ratio"] = team_stats["TD"] / team_stats["INT"]

top_ratio = team_stats.sort_values(
    "TD_INT_Ratio",
    ascending=False
).head(10)
```

``` python
# I created a horizontal bar graph to compare the ten universities with the highest touchdown-to-interception ratios.
sns.barplot(
    data = top_ratio,
    x = "TD_INT_Ratio",
    y = "UniversityName",
    color = "steelblue"
)

plt.title("Top 10 Universities by TD/INT Ratio")
plt.xlabel("Touchdown-to-Interception Ratio")
plt.ylabel("University")
plt.show()
```

![](readme_files/figure-commonmark/cell-19-output-1.png)

Alabama ranked first with the best and most efficient ratio of 4.82,
recording 352 passing touchdowns and 73 interceptions. Oregon ranked
second at 4.08, followed by Ohio State at 3.93. Alabama’s performance
indicates that it was particularly effective at generating passing
touchdowns while limiting interceptions.

## Results and Discussion

The results show that college football offenses did not become
substantially more pass-oriented between 2010 and 2020, although passing
efficiency improved slightly across the dataset. Alabama showed a larger
change, especially after 2017, as it passed more often and became more
efficient. Alabama also ranked second in yards per attempt and first in
touchdown-to-interception ratio among universities with complete
records, showing the greatest overall positive usage of the pass.

## Limitations

There were a few but not many. The analysis does not account for
opponent strength or other factors that may influence offensive
performance. I would also like to incorporate the run more next time
individually to see who is most successful at that.

## Conclusion

Through cleaning, grouping, reshaping, and visualizing the data, I was
able to identify changes in offensive strategy and compare passing
efficiency across college football programs. The main takeaway is that
passing frequency alone is not a strong indicator of passing efficiency.
Alabama’s progression provides an example of how a program can increase
its reliance on the passing game while also improving its effectiveness,
leading to more Championships during that decade. I am excited to see
where College Football turns next.

## Reference

- College Football Original Dataset, Raw Data (2010–2020), compiled from
  ESPN as identified in the supplied CSV.
