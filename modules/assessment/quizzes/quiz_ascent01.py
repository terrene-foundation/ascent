# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 1 — AI-Resilient Assessment Questions

Statistics, Probability & Data Fluency
Covers: Python basics, Polars, DataExplorer, PreprocessingPipeline, ModelVisualizer
"""

QUIZ = {
    "module": "ASCENT01",
    "title": "Statistics, Probability & Data Fluency",
    "questions": [
        # ── Lesson 1: Python basics, variables, f-strings ─────────────────
        {
            "id": "1.1.1",
            "lesson": "1.1",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student wrote this code to report the average HDB resale price. "
                "The output is 'Average HDB price: 28.8°C' instead of 'Average HDB price: S$485,000'. What are the two bugs?"
            ),
            "code": (
                "mean_price = 485000\n"
                "celsius_avg = 28.8\n"
                "print(f'Average HDB price: {celsius_avg:.1f}°C')"
            ),
            "options": [
                (
                    "A) The f-string uses the wrong variable, and the number format is for a temperature"
                ),
                (
                    "B) The file does not import polars, and the f-string uses the wrong variable name"
                ),
                (
                    "C) mean_price must be a float, and an f-string cannot show a currency sign like S$"
                ),
                "D) load_dotenv() is missing, and the number of decimal places is wrong",
            ],
            "answer": "A",
            "explanation": (
                "The f-string uses celsius_avg (28.8) instead of mean_price (485000), "
                "and there is no currency prefix or thousands separator. "
                "The correct print would be: print(f'Average HDB price: S${mean_price:,.0f}')"
            ),
            "learning_outcome": "Use variables and f-string formatting correctly",
        },
        {
            "id": "1.1.2",
            "lesson": "1.1",
            "type": "context_apply",
            "difficulty": "foundation",
            "question": (
                "In Exercise 1, you load sg_weather.csv and add the column mean_temperature_c. "
                "If you then call df.describe(), the std dev of mean_temperature_c is 0.94. "
                "What does this tell you about Singapore's temperature data, "
                "and which expression keeps only the mean and std rows of the describe() table?"
            ),
            "code": (
                "stats = df.describe()\n"
                "# Keep only the mean and std rows"
            ),
            "options": [
                (
                    "A) The temperature varies widely; stats.filter(pl.col('statistic').is_in(['mean', "
                    "'std']))"
                ),
                "B) The temperature varies little; stats.select(['mean', 'std'])",
                "C) The temperature varies widely; stats.select(['mean', 'std'])",
                (
                    "D) The temperature varies little; stats.filter(pl.col('statistic').is_in(['mean', "
                    "'std']))"
                ),
            ],
            "answer": "D",
            "explanation": (
                "Singapore is near the equator, so its temperature varies little during the year. "
                "The small std dev shows this. "
                "describe() returns a column called 'statistic' with rows like 'mean', 'std', etc., "
                "so you filter on that column. select() fails, because no column is named 'mean' or 'std'."
            ),
            "learning_outcome": "Interpret describe() output and understand equatorial climate patterns",
        },
        {
            "id": "1.1.3",
            "lesson": "1.1",
            "type": "output_interpret",
            "difficulty": "foundation",
            "question": (
                "When you print the data types in Exercise 1, you see 'weather_condition: String'. "
                "A student then runs df.select(pl.col('weather_condition').mean()). "
                "What happens, and which expression correctly finds the date of the wettest day?"
            ),
            "options": [
                "A) No error, because mean() works on any column type; df['date'].max()",
                (
                    "B) AttributeError, because expressions have no mean(); df.filter(pl.col('rainfall_mm') >"
                    " 0).sort('rainfall_mm')['date'][0]"
                ),
                (
                    "C) InvalidOperationError, because text has no mean; df.filter(pl.col('rainfall_mm') == "
                    "df['rainfall_mm'].max())['date'][0]"
                ),
                (
                    "D) No error, because Polars turns the text into numbers first; df['rainfall_mm'].max()"
                ),
            ],
            "answer": "C",
            "explanation": (
                "Inside an expression, Polars raises InvalidOperationError when you ask for the mean of a"
                " text column. Take care with the short form df['weather_condition'].mean(): it returns "
                "None and gives no error. To find the wettest day, keep the rows where the rainfall "
                "equals the highest rainfall, then read the date from the result. The code in option B "
                "sorts the rainy days from the least rain to the most, so it gives the date with the "
                "least rain."
            ),
            "learning_outcome": "Distinguish Polars dtype constraints and use filter-with-max pattern",
        },
        # ── Lesson 2: Filtering, with_columns, method chaining ────────────
        {
            "id": "1.2.1",
            "lesson": "1.2",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "This code should keep the HDB transactions between S$300k and S$500k. "
                "It stops with 'TypeError: the truth value of an Expr is ambiguous'. What is wrong?"
            ),
            "code": (
                "affordable = hdb.filter(\n"
                "    pl.col('resale_price') >= 300_000 & pl.col('resale_price') <= 500_000\n"
                ")"
            ),
            "options": [
                (
                    "A) The brackets around each condition are missing, so & first joins 300_000 to the next "
                    "pl.col()"
                ),
                (
                    "B) The sign & should be the word 'and', because Polars needs this word to join two "
                    "conditions"
                ),
                (
                    "C) filter() does not accept two conditions at once, so the code needs filter().filter()"
                ),
                (
                    "D) pl.col() cannot be compared with 300_000, because the underscores turn the number "
                    "into text"
                ),
            ],
            "answer": "A",
            "explanation": (
                "& binds more tightly than >= and <=. Python reads the line as pl.col(...) >= (300_000 & "
                "pl.col(...)) <= 500_000. This is a chain of two comparisons, and Python needs a True or "
                "False from the first one. A Polars expression has no single True or False, so it raises "
                "TypeError. The word 'and' gives the same error. The fix: (pl.col('resale_price') >= "
                "300_000) & (pl.col('resale_price') <= 500_000)"
            ),
            "learning_outcome": "Apply correct parenthesisation when combining Polars Boolean conditions",
        },
        {
            "id": "1.2.2",
            "lesson": "1.2",
            "type": "architecture_decision",
            "difficulty": "foundation",
            "question": (
                "In Exercise 2, you add a price_per_sqm column to the HDB DataFrame. A student writes two"
                " lines: hdb = hdb.with_columns((pl.col('resale_price') / "
                "pl.col('floor_area_sqm')).alias('price_per_sqm')) then hdb = "
                "hdb.with_columns(pl.col('price_per_sqm').round(2).alias('price_per_sqm')). Which single "
                "with_columns() call gives the same result?"
            ),
            "options": [
                (
                    "A) hdb.with_columns((pl.col('resale_price') / "
                    "pl.col('floor_area_sqm')).alias('price_per_sqm'), pl.col('price_per_sqm').round(2))"
                ),
                (
                    "B) hdb.with_columns(pl.col('resale_price') / "
                    "pl.col('floor_area_sqm').round(2).alias('price_per_sqm'))"
                ),
                (
                    "C) hdb.with_columns((pl.col('resale_price') / "
                    "pl.col('floor_area_sqm')).round(2).alias('price_per_sqm'))"
                ),
                (
                    "D) hdb.with_columns((pl.col('resale_price') / pl.col('floor_area_sqm')).round(2))"
                ),
            ],
            "answer": "C",
            "explanation": (
                "You can chain Polars expressions before .alias(), so compute and round in one "
                "expression. The single with_columns() call never creates the intermediate DataFrame with"
                " the unrounded column. The saving is small here, but it adds up in a pipeline with many "
                "steps on a large table, and one expression is easier to read. Option A raises "
                "ColumnNotFoundError: the expressions in one call do not see each other's new columns. "
                "Option B rounds the floor area, not the result. Without a name for the whole expression,"
                " options B and D write the result over resale_price."
            ),
            "learning_outcome": "Compose Polars expressions efficiently inside with_columns()",
        },
        {
            "id": "1.2.3",
            "lesson": "1.2",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Exercise 2 creates a price_tier column using pl.when().then().otherwise(), "
                "then counts the four tiers in the table tier_counts (columns price_tier and count). "
                "Which expression correctly computes "
                "the fraction of all transactions that fall in the 'premium' tier?"
            ),
            "options": [
                "A) tier_counts.filter(pl.col('price_tier') == 'premium')['count'].sum() / tier_counts['count'].mean()",
                "B) tier_counts['price_tier'].value_counts()['premium']",
                "C) tier_counts.filter(pl.col('price_tier') == 'premium')['count'][0] / tier_counts.height",
                "D) hdb.filter(pl.col('price_tier') == 'premium').height / hdb.height",
            ],
            "answer": "D",
            "explanation": (
                "Option D uses .height (row count) on the transactions: the premium rows divided by all rows. "
                "Option A divides by the mean count of a tier, not by the total. "
                "Option C divides by tier_counts.height, which is 4, the number of tiers. "
                "Dividing by tier_counts['count'].sum() would be right. "
                "Option B raises ColumnNotFoundError, because 'premium' is a value and not a column."
            ),
            "learning_outcome": "Derive proportions from group_by/agg output",
        },
        # ── Lesson 3: Functions, group_by, agg ───────────────────────────
        {
            "id": "1.3.1",
            "lesson": "1.3",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student wants the IQR of the resale price for each town. The code runs, "
                "but the result holds a list of zeros for every town. What is wrong?"
            ),
            "code": (
                "import pandas as pd\n"
                "district_stats = (\n"
                "    hdb.group_by('town')\n"
                "    .agg(\n"
                "        pd.Series(pl.col('resale_price')).quantile(0.75)\n"
                "        - pd.Series(pl.col('resale_price')).quantile(0.25)\n"
                "    )\n"
                ")"
            ),
            "options": [
                (
                    "A) pd.Series() holds the expression as one single item, so both quantiles are that item"
                ),
                (
                    "B) group_by('town') puts only one sale in each group, and the IQR of a single price is 0"
                ),
                "C) agg() returns zeros when the new column does not get a name from .alias()",
                (
                    "D) The two quantiles are in the wrong order, and Polars turns each negative result into "
                    "0"
                ),
            ],
            "answer": "A",
            "explanation": (
                "A Polars expression is a plan, not data, so pandas never sees the prices. "
                "It holds one item, the expression itself, and every quantile of one item is that item. "
                "Polars then computes each price minus itself. "
                "This course uses Polars only. Inside agg(), write: "
                "(pl.col('resale_price').quantile(0.75) - pl.col('resale_price').quantile(0.25)).alias('iqr_price')"
            ),
            "learning_outcome": "Use Polars native quantile inside group_by/agg without pandas",
        },
        {
            "id": "1.3.2",
            "lesson": "1.3",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Suppose you run the district_stats aggregation from Exercise 3 on another dataset, and "
                "the cv_price_pct column shows 41.5 for Town A and 18.4 for Town B. A buyer wants "
                "predictable prices. Which town should they choose, and why?"
            ),
            "options": [
                (
                    "A) Town A: its CV is higher, so its prices follow the average price more closely"
                ),
                "B) Town B: its CV is lower, so its average price is lower than in Town A",
                (
                    "C) Town B: its CV is lower, so its prices differ less from their average, in percent"
                ),
                "D) Either town: a CV below 50% means that prices in a town hardly differ",
            ],
            "answer": "C",
            "explanation": (
                "Coefficient of variation = std / mean * 100. A higher CV means prices are more spread "
                "out relative to the average. It says nothing about how high the average is. The CV alone"
                " also does not say why prices differ: a town may, for example, sell a wider mix of flat "
                "types. These figures cover all flat types together, so compare the CV within one flat "
                "type before you conclude that similar flats differ in price. In Town A the standard "
                "deviation is 41.5% of the mean price, in Town B only 18.4%."
            ),
            "learning_outcome": "Interpret coefficient of variation as a relative dispersion metric",
        },
        {
            "id": "1.3.3",
            "lesson": "1.3",
            "type": "process_doc",
            "difficulty": "intermediate",
            "question": (
                "You have the district_stats table from Exercise 3 and want a DataFrame with the columns "
                "[town, transaction_count, median_price, cv_price_pct] "
                "for the 5 towns with the LOWEST transaction count. "
                "Which chain gives it, and why?"
            ),
            "options": [
                (
                    "A) district_stats.sort('transaction_count').head(5).select('town', 'transaction_count', "
                    "'median_price', 'cv_price_pct') — sort() puts the lowest counts first"
                ),
                "B) district_stats.sort('transaction_count', descending=True).head(5).select('town', 'transaction_count', 'median_price', 'cv_price_pct') — descending means that the lowest counts come first",
                "C) district_stats.filter(pl.col('transaction_count') < 5).select('town', 'transaction_count', 'median_price', 'cv_price_pct') — filter keeps the five lowest rows",
                "D) district_stats.sort('transaction_count').tail(5).select('town', 'transaction_count', 'median_price', 'cv_price_pct') — tail(5) keeps the five lowest rows",
            ],
            "answer": "A",
            "explanation": (
                "sort() is ascending by default, so the lowest counts come first and head(5) keeps them. "
                "Options B and D both return the five towns with the MOST transactions. "
                "Option C keeps towns with fewer than 5 transactions, which is a different question. "
                "Sorting in descending order and then taking tail(5) would find the same five towns, "
                "but it is harder to read."
            ),
            "learning_outcome": "Combine sort() and head/tail correctly for extremes",
        },
        # ── Lesson 4: Joins, multi-table data ────────────────────────────
        {
            "id": "1.4.1",
            "lesson": "1.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student repeats the join from Exercise 4 but leaves out one earlier step. Now every row "
                "has null for distance_to_mrt_km. They inspect both tables and find that the join key "
                "in hdb is 'ANG MO KIO' but in mrt_by_town it is 'Ang Mo Kio'. "
                "Which of the following fixes this without changing the data files?"
            ),
            "code": (
                "# mrt_by_town has one row per town\n"
                "hdb_enriched = hdb.join(\n"
                "    mrt_by_town,\n"
                "    on='town',\n"
                "    how='left',\n"
                ")"
            ),
            "options": [
                (
                    "A) Change how='left' to how='inner', so that the join has to find a match for every row"
                ),
                "B) Reverse the join: mrt_by_town.join(hdb, on='town', how='left')",
                "C) Use join_asof(), which also matches names that are nearly the same",
                "D) Add a lowercase town column to both DataFrames, and join on that column",
            ],
            "answer": "D",
            "explanation": (
                "Join keys must match exactly, and Polars treats capital and small letters as different. "
                "The fix is to bring both keys to the same case before joining: "
                "hdb.with_columns(pl.col('town').str.to_lowercase().alias('town_key')) and similarly for "
                "mrt_by_town, then join on 'town_key'. Exercise 4 does the same with str.to_uppercase(). "
                "An inner join would drop every row here, because no key matches. join_asof() finds the "
                "nearest number or date, not a similar name."
            ),
            "learning_outcome": "Diagnose and fix join failures caused by case mismatch",
        },
        {
            "id": "1.4.2",
            "lesson": "1.4",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 4, the last group_by('town') uses .first() for the distance_to_mrt_km column, "
                "although it uses .mean() and .median() for the prices. "
                "Why is .first() a good choice for this column?"
            ),
            "options": [
                (
                    "A) The distance has one value per town, so all the rows in a group hold the same value"
                ),
                (
                    "B) .first() sorts the rows of each town, so it returns the flat that is nearest to a "
                    "station"
                ),
                (
                    "C) .mean() works only on price columns, so it would raise a type error for a distance"
                ),
                (
                    "D) group_by() needs .first() for every column that came from another table by a join"
                ),
            ],
            "answer": "A",
            "explanation": (
                "The distance was joined from a town-level table, so every HDB transaction "
                "in a town carries the same distance_to_mrt_km value. "
                "The mean of identical values gives the same number, so .mean() would not be a mistake. "
                "But it suggests that the distance differs from flat to flat. "
                ".first() makes the grain of the data clear: one value for each town."
            ),
            "learning_outcome": "Choose the correct aggregation function based on data grain and join structure",
        },
        # ── Lesson 5: Window functions, lazy frames ───────────────────────
        {
            "id": "1.5.1",
            "lesson": "1.5",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "monthly_prices is sorted by town, then by month. A student adds a 12-month rolling average. "
                "ANG MO KIO, the first town, has null in its first 11 months, as expected. But BEDOK, "
                "the second town, already has a value in its first month. What is the bug?"
            ),
            "code": (
                "monthly_prices = monthly_prices.with_columns(\n"
                "    pl.col('median_price_sqm')\n"
                "    .rolling_mean(window_size=12)\n"
                "    .alias('rolling_12m_price_sqm'),\n"
                ")"
            ),
            "options": [
                (
                    "A) Without min_samples=12, rolling_mean() gives a value before the window is full"
                ),
                "B) Without .over('town'), the window runs on from one town into the next one",
                (
                    "C) window_size=12 means 12 days, so a window of 12 months must be written '12mo'"
                ),
                "D) The table must be sorted by month first, so that all towns start together",
            ],
            "answer": "B",
            "explanation": (
                "Without .over('town'), Polars moves the window over all rows in order and crosses town "
                "boundaries. The value in BEDOK's first month is the average of that month and the last "
                "11 months of ANG MO KIO. .over('town') partitions the window function so each town is "
                "processed independently, and each town then starts with 11 nulls. window_size counts "
                "rows, here one per month. min_samples is not the cause: when you leave it out, the "
                "window must be full, as the 11 nulls of ANG MO KIO show."
            ),
            "learning_outcome": "Apply .over() for per-group window functions",
        },
        {
            "id": "1.5.2",
            "lesson": "1.5",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "Suppose a table like recent_yoy in Exercise 5 shows Town A with mean_yoy_pct = 8.2 and "
                "std_yoy_pct = 6.1, while Town B has mean_yoy_pct = 7.8 and std_yoy_pct = 1.3. An "
                "investment analyst asks: which town had steadier price growth? Which answer do the "
                "numbers support?"
            ),
            "options": [
                "A) Town A: its mean / std is only 1.3, against 6.0 for Town B",
                "B) Both towns: their mean growth rates differ by only 0.4 points",
                "C) Town B: its std / mean is only 17%, against 74% for Town A",
                "D) Town A: its mean growth is higher, so its prices are less likely to fall",
            ],
            "answer": "C",
            "explanation": (
                "The steadiness of growth is measured by the coefficient of variation of the growth rate "
                "(std_yoy / mean_yoy). Town A: 6.1/8.2 = 74%, highly volatile. Town B: 1.3/7.8 = 17%, "
                "very consistent. The higher the ratio std / mean, the less steady the growth. An "
                "investor who wants steady annual growth would prefer Town B despite its slightly lower "
                "mean. Past growth does not guarantee future growth."
            ),
            "learning_outcome": "Apply CV to assess volatility of time-series growth rates from exercise output",
        },
        {
            "id": "1.5.3",
            "lesson": "1.5",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student writes a lazy frame pipeline. The script runs without error, but it prints "
                "a text that starts with 'naive plan' and shows no towns and no numbers. What is the bug?"
            ),
            "code": (
                "result = (\n"
                "    monthly_prices.lazy()\n"
                "    .filter(pl.col('transaction_date') >= pl.date(2021, 1, 1))\n"
                "    .drop_nulls('yoy_price_change_pct')\n"
                "    .group_by('town').agg(\n"
                "        pl.col('yoy_price_change_pct').mean().alias('mean_yoy_pct')\n"
                "    )\n"
                "    .sort('mean_yoy_pct', descending=True)\n"
                ")\n"
                "print(result.head(10))"
            ),
            "options": [
                (
                    "A) lazy() does not work on a DataFrame, so the plan must start with pl.scan_parquet()"
                ),
                "B) .collect() is missing, so result holds a plan for the query and not the data",
                "C) group_by() is not supported on a LazyFrame, so the plan stops at that step",
                "D) sort() must come before group_by() in a lazy plan, so Polars does not run it",
            ],
            "answer": "B",
            "explanation": (
                "Without .collect(), the variable holds a LazyFrame (a query plan), not a DataFrame. "
                "Calling .head(10) on a LazyFrame returns another LazyFrame. "
                "print() shows the plan, not actual data. "
                "Add .collect() after .sort() to materialise the result."
            ),
            "learning_outcome": "Understand that LazyFrame requires .collect() to materialise results",
        },
        # ── Lesson 6: ModelVisualizer, EDA charts ─────────────────────────
        {
            "id": "1.6.1",
            "lesson": "1.6",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student tries to create a correlation heatmap in Exercise 6 but gets a "
                "TypeError on the viz.confusion_matrix() call. What is wrong?"
            ),
            "code": (
                "from kailash_ml import ModelVisualizer\n"
                "viz = ModelVisualizer()\n"
                "# hdb_numeric is a Polars DataFrame with numeric columns\n"
                "fig = viz.confusion_matrix(\n"
                "    matrix=hdb_numeric,\n"
                "    labels=numeric_cols,\n"
                ")"
            ),
            "options": [
                (
                    "A) confusion_matrix() has the name confusion_heatmap() when the table holds numbers"
                ),
                "B) matrix must be a NumPy array, because a Polars DataFrame has no row labels",
                (
                    "C) confusion_matrix() compares y_true with y_pred; it does not draw correlations"
                ),
                "D) labels must be a Polars Series, because a Python list has no data type",
            ],
            "answer": "C",
            "explanation": (
                "ModelVisualizer.confusion_matrix(y_true, y_pred, labels) counts how often each predicted "
                "class met each true class. Python raises TypeError because there is no parameter called matrix. "
                "In Exercise 6, the correlations are computed with pl.corr() in a nested loop, "
                "collected in a list[list[float]] and passed to go.Heatmap(z=...)."
            ),
            "learning_outcome": "Tell a confusion matrix from a correlation heatmap and choose the right chart",
        },
        {
            "id": "1.6.2",
            "lesson": "1.6",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "Exercise 6 draws the median HDB price by town with px.bar(). A student wants to use "
                "viz.feature_importance() instead, because it also draws bars. Why does this not work?"
            ),
            "options": [
                "A) The towns are sorted by price, and it needs them in the order of their names",
                "B) It can show no more than ten bars, and there are 26 towns in the table",
                "C) It needs a Polars Series that has the names of the towns as its index",
                (
                    "D) It needs the values of a trained model, and these medians do not come from one"
                ),
            ],
            "answer": "D",
            "explanation": (
                "feature_importance(model, feature_names) asks a trained model how much each input "
                "mattered, and draws the answer. Without a model it has nothing to draw. Plotly's "
                "px.bar() takes any table and the names of two columns, so it suits prices, volumes and "
                "other summaries. ModelVisualizer has three general charts of its own: histogram(), "
                "scatter() and box_plot()."
            ),
            "learning_outcome": "Choose between a model chart and a general chart",
        },
        {
            "id": "1.6.3",
            "lesson": "1.6",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "After running Exercise 6 and examining ex6_correlation_heatmap.html, you find that "
                "resale_price and floor_area_sqm have Pearson r = 0.736, while price_per_sqm and year "
                "have r = 0.250. Which ModelVisualizer call draws a scatter plot of price_per_sqm against"
                " year, and what does r = 0.250 say about these two columns?"
            ),
            "options": [
                (
                    "A) viz.scatter(hdb, x='year', y='price_per_sqm'); the price per sqm tended to be higher "
                    "in later years"
                ),
                (
                    "B) viz.scatter(hdb, x='year', y='resale_price'); larger flats tended to be sold in later"
                    " years"
                ),
                (
                    "C) viz.histogram(hdb, column='price_per_sqm'); a quarter of the flats cost more in later"
                    " years"
                ),
                (
                    "D) viz.scatter(hdb, x='year', y='price_per_sqm'); the price per sqm rose by about 25% in"
                    " each year"
                ),
            ],
            "answer": "A",
            "explanation": (
                "viz.scatter() takes a Polars DataFrame and the names of the columns for x and y. It "
                "leaves out the rows in which one of the two values is null. A positive r between year "
                "and price_per_sqm says that buyers tended to pay more per square metre in later years. "
                "The price is divided by the floor area, so this is not only an effect of larger flats. r"
                " = 0.250 is weak: prices within one year still differ a lot, and r does not say how many"
                " dollars, or how many percent, the price rose per year."
            ),
            "learning_outcome": "Construct correct ModelVisualizer scatter() call and interpret correlation direction",
        },
        # ── Lesson 7 & 8: DataExplorer, PreprocessingPipeline ─────────────
        {
            "id": "1.7.1",
            "lesson": "1.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student wants DataExplorer to report column pairs with a correlation above 0.85. The code stops "
                "with 'TypeError: DataExplorer.__init__() takes 1 positional argument but 2 were given'. "
                "What is wrong?"
            ),
            "code": (
                "from kailash_ml import AlertConfig, DataExplorer\n"
                "\n"
                "explorer = DataExplorer(\n"
                "    AlertConfig(high_correlation_threshold=0.85)\n"
                ")"
            ),
            "options": [
                "A) AlertConfig cannot be imported from kailash_ml, so Python passes an empty object",
                "B) DataExplorer takes no settings; pass the AlertConfig to explorer.profile() instead",
                "C) AlertConfig needs all eight thresholds; one alone is not enough",
                (
                    "D) DataExplorer takes its settings only by name, here alert_config=AlertConfig(...)"
                ),
            ],
            "answer": "D",
            "explanation": (
                "DataExplorer's settings, alert_config and output_format, are keyword-only arguments: you"
                " must write the name. The '1 positional argument' in the message is the object itself "
                "(self), and the AlertConfig without a name is the second. Write "
                "DataExplorer(alert_config=AlertConfig(high_correlation_threshold=0.85)). The names "
                "inside AlertConfig matter too: the field is high_correlation_threshold. Every threshold "
                "has a default, so you set only the ones you want to change."
            ),
            "learning_outcome": "Pass an AlertConfig to DataExplorer by keyword and read the TypeError when the name is missing",
        },
        {
            "id": "1.7.2",
            "lesson": "1.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "Running DataExplorer on the raw taxi trips (sg_taxi_trips.parquet) gives, among others, this alert:\n\n"
                "  {'type': 'high_cardinality', 'column': 'pickup_datetime', 'value': 0.9897, 'severity': 'info'}\n\n"
                "The column holds the date and time as text. "
                "What does the alert mean for feature engineering, and what should you do with this "
                "column before training a tree model?"
            ),
            "options": [
                (
                    "A) Almost every row has its own value; make new columns for the hour and the weekday"
                ),
                (
                    "B) Almost every row has a null in this column; drop the column before the training"
                ),
                (
                    "C) Almost every row has its own value; one-hot encode the text, so that no detail is "
                    "lost"
                ),
                "D) Almost every row already holds a number; use the column without any encoding",
            ],
            "answer": "A",
            "explanation": (
                "The value is the number of different values divided by the number of rows. Near 1.0, "
                "almost every row has its own value. An encoding would then give almost every trip its "
                "own number or column, and a pattern learned from it does not help with new trips. So do "
                "not encode the raw text. Turn it into a datetime first, and then make new columns from "
                "parts that repeat, such as the hour and the weekday. The hour has only 24 values, and "
                "many trips share each one, so a model can learn from it. Exercise 8 creates hour_of_day "
                "and day_of_week in this way."
            ),
            "learning_outcome": "Interpret DataExplorer HIGH_CARDINALITY alert and decide on feature engineering action",
        },
        {
            "id": "1.8.1",
            "lesson": "1.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "The income column holds the values 3,000, 3,200, 3,500, 4,000 and 30,000, and one missing value. "
                "After this setup() call, no value is missing, but the student did not choose how to fill the gap. "
                "What did setup() put there, and what is better for this column?"
            ),
            "code": (
                "from kailash_ml import PreprocessingPipeline\n"
                "pipeline = PreprocessingPipeline()\n"
                "result = pipeline.setup(\n"
                "    data=customers,\n"
                "    target='late_payment',\n"
                "    train_size=0.8,\n"
                "    seed=42,\n"
                "    normalize=False,\n"
                ")"
            ),
            "options": [
                (
                    "A) 0, the default for numbers; fill_null(3_500) after setup() would put in a typical "
                    "income"
                ),
                (
                    "B) Nothing, because it removed the row; this is better, as a row with a gap cannot help "
                    "a model"
                ),
                (
                    "C) The mean, 8,740; imputation_strategy='median' would put in 3,500, a typical income"
                ),
                (
                    "D) The median, 3,500; imputation_strategy='mean' would also count the high income of "
                    "30,000"
                ),
            ],
            "answer": "C",
            "explanation": (
                "The default is imputation_strategy='mean'. The mean is (3,000 + 3,200 + 3,500 + 4,000 + "
                "30,000) / 5 = 8,740, more than twice the income of four of the five customers. The "
                "median is the middle value, 3,500, and one extreme value hardly moves it. For a skewed "
                "column, the median is usually the better choice. The default does not know your data, so"
                " write the strategy down, as Exercise 8 does. Missing categories are filled with the "
                "most frequent category under both settings."
            ),
            "learning_outcome": "Configure PreprocessingPipeline with imputation to handle null values",
        },
        {
            "id": "1.8.2",
            "lesson": "1.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You need to prepare a credit scoring dataset for two classifiers: a logistic regression with an "
                "L1 (Lasso) penalty, and LightGBM. Some columns are categories without an order, such as the "
                "loan purpose. PreprocessingPipeline has normalize and categorical_encoding parameters. "
                "Which settings suit each model, and why do they differ?"
            ),
            "options": [
                (
                    "A) Both models: normalize=True and one-hot encoding. Every model compares the sizes of "
                    "its inputs"
                ),
                (
                    "B) Both models: normalize=False and ordinal encoding. Scaling the inputs does not change"
                    " a model"
                ),
                (
                    "C) L1 model: normalize=False, ordinal. LightGBM: normalize=True, one-hot. Trees are more"
                    " sensitive to scale"
                ),
                (
                    "D) L1 model: normalize=True, one-hot. LightGBM: normalize=False, ordinal. Only the L1 "
                    "penalty depends on scale"
                ),
            ],
            "answer": "D",
            "explanation": (
                "The L1 penalty adds up the sizes of all coefficients. A feature measured in small "
                "numbers needs a large coefficient for the same effect, so without scaling it is "
                "penalised more than a feature measured in large numbers. Normalisation removes this "
                "distortion. With ordinal codes, a linear model would treat category 4 as four times "
                "category 1. One-hot columns avoid this. LightGBM only asks whether a value lies above a "
                "threshold, so scaling adds no benefit, and several splits can separate the ordinal "
                "codes, which are usually good enough."
            ),
            "learning_outcome": "Select correct normalisation and encoding for different model families",
        },
        # ── Additional questions covering lessons 1–8 breadth ─────────────
        {
            "id": "1.1.4",
            "lesson": "1.1",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student loads data in Exercise 1 using a hardcoded path. What is wrong with this, and "
                "what does the course do instead?"
            ),
            "code": (
                "import polars as pl\n"
                "df = pl.read_csv('/Users/student/Downloads/sg_weather.csv')"
            ),
            "options": [
                (
                    "A) read_csv() cannot open a file outside the project; the course uses pl.scan_csv()"
                ),
                "B) The path exists only on this computer; the course uses ASCENTDataLoader",
                "C) Polars cannot read the CSV format; the course uses .parquet files only",
                (
                    "D) The imports are in the wrong order; the course imports ASCENTDataLoader first"
                ),
            ],
            "answer": "B",
            "explanation": (
                "ASCENTDataLoader abstracts the file location — it resolves paths correctly on any "
                "machine, handles Colab vs local differences, and caches downloads. Hardcoded paths "
                "(/Users/student/...) fail immediately on any other system. The exercises use this loader"
                " for all course datasets: from shared import ASCENTDataLoader; loader = "
                "ASCENTDataLoader(); df = loader.load('ascent01', 'sg_weather.csv')."
            ),
            "learning_outcome": "Use ASCENTDataLoader for portable data loading across all exercise formats",
        },
        {
            "id": "1.4.3",
            "lesson": "1.4",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "After the join in Exercise 4, nearest_mrt is null in 28,723 of the 150,750 rows: "
                "five towns have no match in the station table. "
                "Which Polars expression correctly filters the enriched DataFrame to keep ONLY "
                "rows that have a valid MRT match, and what does this operation risk?"
            ),
            "options": [
                (
                    "A) hdb_enriched.drop_nulls(); no risk, because it drops only the rows that have no MRT "
                    "match"
                ),
                (
                    "B) hdb_enriched.filter(pl.col('nearest_mrt').is_not_null()); all sales of five towns are"
                    " lost"
                ),
                (
                    "C) hdb_enriched.fill_null('Unknown'); no risk, because the table keeps all of its "
                    "150,750 rows"
                ),
                (
                    "D) hdb_enriched.filter(pl.col('nearest_mrt') != None); all sales of five towns are lost"
                ),
            ],
            "answer": "B",
            "explanation": (
                "is_not_null() is the correct Polars predicate for non-null filtering. A comparison with "
                "None gives null for every row, so filter() would keep no rows at all. drop_nulls() "
                "without a column name also drops rows with a missing floor area or storey range. "
                "fill_null() removes no rows, so the five towns stay in the table. Dropping rows can bias"
                " the result, if prices in these towns differ from the others. This risk is real: about "
                "19% of the sales are lost, and one of the five towns is CENTRAL AREA, which has one of "
                "the highest median prices."
            ),
            "learning_outcome": "Apply is_not_null() for null filtering and identify selection bias risk from dropping rows",
        },
        {
            "id": "1.6.4",
            "lesson": "1.6",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student runs this .py script and sees the chart in the browser. The teaching assistant asks for the "
                "chart as an HTML file, but the student finds no such file. What is wrong?"
            ),
            "code": (
                "fig = viz.histogram(hdb, column='resale_price')\n"
                "fig.show()"
            ),
            "options": [
                "A) fig.show() saves the file, but only after the browser tab is closed",
                "B) fig.show() only displays the chart; fig.write_html() saves it as a file",
                "C) fig.show() saves a file only in Jupyter; a script needs fig.save()",
                "D) viz.histogram() returns a picture; a picture cannot become an HTML file",
            ],
            "answer": "B",
            "explanation": (
                "fig.show() opens the chart in a browser tab, or inside a notebook, and leaves no file behind. "
                "fig.write_html() saves the chart as one HTML file that anybody can open in a browser. "
                "It works in scripts and in notebooks. "
                "Exercise 6 uses it for every chart."
            ),
            "learning_outcome": "Use fig.write_html() to save a chart and fig.show() to display it",
        },
        {
            "id": "1.3.4",
            "lesson": "1.3",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 3, you loop over the top 15 rows of district_stats with "
                "iter_rows(named=True). A student suggests looping over .to_dicts() instead. Does the "
                "choice matter for 15 rows, and does it matter for 500,000 rows?"
            ),
            "options": [
                (
                    "A) Not for 15 rows. For 500,000, to_dicts() uses less memory: it returns one list, not "
                    "many dicts"
                ),
                (
                    "B) Yes, for both. iter_rows() returns tuples without column names, even with named=True"
                ),
                (
                    "C) Not for 15 rows. For 500,000, iter_rows() uses less memory: it gives one dict at a "
                    "time"
                ),
                (
                    "D) Not for any size. Both build the full list of dicts before the loop reads the first "
                    "row"
                ),
            ],
            "answer": "C",
            "explanation": (
                "Both produce the same output for small DataFrames. "
                "iter_rows() is a generator — it yields rows one by one and keeps only a small buffer in memory. "
                "to_dicts() materialises all rows as a list of dicts upfront — O(n) memory. "
                "For the 15 rows in Exercise 3, the difference is negligible. "
                "For large DataFrames, prefer iter_rows() to avoid memory spikes. "
                "Better still, use a Polars expression: a Python loop over the rows is slow either way."
            ),
            "learning_outcome": "Distinguish iter_rows() lazy generation from to_dicts() full materialisation",
        },
    ],
}

if __name__ == "__main__":
    for q in QUIZ["questions"]:
        print(f"\n{'=' * 60}")
        print(f"[{q['id']}] ({q['type']}) — Lesson {q['lesson']}  [{q['difficulty']}]")
        print(f"{'=' * 60}")
        print(q["question"])
        if q.get("code"):
            print(f"\n```python\n{q['code']}\n```")
        for opt in q["options"]:
            print(f"  {opt}")
        print(f"\nAnswer: {q['answer']}")
