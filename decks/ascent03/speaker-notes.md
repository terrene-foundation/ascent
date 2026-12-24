# Module 3: Supervised ML — Theory to Production — Speaker Notes

Total time: ~182 minutes (3 hours)

One entry for each slide, in the same order as the deck.

---

## Slide 1: Module 3

**Time**: ~30 sec
**Talking points**:

- Read the question aloud and let it sit for a moment.
- This is the story of the Zillow home-buying business.
- The opening case tells it, and the last slides of the module return to it.
- The message of the day: a good prediction is only one part of a good decision.
- If beginners look confused: "Today we learn to build models that work in the real world, not only on a test set."
  **Transition**: "Let us see where we are in the programme."

---

## Slide 2: Where We Are

**Time**: ~30 sec
**Talking points**:

- Quick recap. Ask: "Can someone name one engine from Module 1 and say what it does?"
- We build on these foundations. Module 1 taught you to see data, Module 2 to reason about it.
- Today you learn to predict from it, and to run the result safely.
  **Transition**: "What is new today?"

---

## Slide 3: What Is New Today

**Time**: ~30 sec
**Talking points**:

- Set expectations. The first half of the day is about one good model. The second half is about everything around the model.
- Reassure beginners: we start from "what is supervised learning?" and define every term on the way.
  **Transition**: "Here are the engines so far."

---

## Slide 4: Kailash Engines — Cumulative Map

**Time**: ~30 sec
**Talking points**:

- Show the cumulative picture. Until now students used only kailash-ml engines. Today the Core SDK and DataFlow join.
- Each new engine answers a question we ask today: which settings are best, which version is live, what ran, and what was the result.
  **Transition**: "Eight lessons, one for each exercise."

---

## Slide 5: Module 3 Roadmap

**Time**: ~1 min
**Talking points**:

- Walk through the roadmap. Each lesson has one exercise with the same number.
- Explain the markers in the corner: green is for everyone, blue is the mathematics, purple is for experts. Nobody needs every purple slide today.
  **Transition**: "First, a story."

---

## Slide 6: Opening Case: Zillow Offers

**Time**: ~1 min
**Talking points**:

- Let the number sink in. Ask: "How can that happen to a company with so much price data?" Collect answers, but do not judge them yet.
- The figure is the loss before income taxes of the Homes segment for the full year 2021, from the company results.
  **Transition**: "What did the company say?"

---

## Slide 7: What Went Wrong?

**Time**: ~1 min
**Talking points**:

- Read the two facts slowly. A write-down means that the company lowered the value of the homes in its books.
- We do not know the inside of the model. We only use what the company published. The box is our reading of it.
  **Transition**: "What do we take from this for our own work?"

---

## Slide 8: The Lesson

**Time**: ~1 min
**Talking points**:

- These four questions are the structure of the day. Come back to this table when students ask why a topic matters.
- Do not explain calibration or SHAP yet. The names only show the way.
  **Transition**: "We start at the beginning: how does a machine learn from examples?"

---

## Slide 9: 3.1 — Bias-Variance & Regularisation

**Time**: ~30 sec
**Talking points**:

- Read the questions, not the technical words. Tell students that this lesson explains why almost every later technique exists.
  **Transition**: "What does supervised learning mean?"

---

## Slide 10: What Is Supervised Learning?

**Time**: ~1 min
**Talking points**:

- Start from the basics. Ask for one more example of regression and one of classification.
- The important word is "new". We do not care how well the model knows the examples it has seen. We care about cases it has never seen. That ability is called generalisation.
  **Transition**: "How do we test that ability?"

---

## Slide 11: Training, Validation, and Test Splits

**Time**: ~1 min
**Talking points**:

- Three-way split. A common beginner mistake is to use the test set to choose between models.
- That turns the test set into a validation set, and you no longer have an honest measure of generalisation.
  **Transition**: "There is a second way to cheat without noticing."

---

## Slide 12: Leakage — A Column That Knows the Answer

**Time**: ~1 min
**Talking points**:

- Seven of the eight exercises start with this line. Exercise 3.7 drops only the leaking column. It keeps customer\_id as the name of each row, but never uses it as a feature.
- The leaking column was put into the made-up data on purpose.
- Leakage gives wonderful test scores and useless models, because the test rows contain the leaking column too.
  **Transition**: "Now a simple model, so that we can watch it fail."

---

## Slide 13: Simple Linear Regression

**Time**: ~30 sec
**Talking points**:

- Start simple. Everyone understands a straight line.
- The question is how to find the best line. The number for the flat is an example.
  **Transition**: "Which line is the best line?"

---

## Slide 14: OLS — Finding the Best Line

**Time**: ~1 min
**Talking points**:

- A residual is the actual value minus the predicted value.
- Least squares makes the sum of the squared residuals as small as possible.
- The mean of the squared residuals is the MSE, the error measure of Exercise 3.1.
- The formula needs the matrix X transpose X to be invertible.
- If two features carry the same information, it is not.
- Ridge will repair that.
- If beginners look confused: "The computer tries to make the red distances between points and line small. The formula is the exact answer."
  **Transition**: "Real data is rarely a straight line."

---

## Slide 15: Polynomial Regression

**Time**: ~30 sec
**Talking points**:

- Key insight: polynomial regression is still linear regression.
- We only add new features: x squared, x cubed and so on.
- Exercise 3.1 fits degrees from 1 to 20 to points that follow a sine curve with noise.
  **Transition**: "What happens when the degree grows?"

---

## Slide 16: Overfitting vs Underfitting

**Time**: ~1 min
**Talking points**:

- The dots are the same in all three pictures. The left model is a straight line, the right model passes through every dot.
- Only the comparison of the two errors shows the difference. The training error alone would choose the right picture.
- If beginners look confused: "A student who memorises old exam answers gets full marks on the old exam and fails the new one."
  **Transition**: "The same thing as one curve."

---

## Slide 17: Error Against Model Complexity

**Time**: ~1 min
**Talking points**:

- This is the picture to remember. A training error near zero is not good news: the model may be memorising.
- The gap between the two curves is the sign of overfitting. Exercise 3.1 prints both errors for six degrees.
  **Transition**: "Why does the test error have two ends? Two different kinds of mistake."

---

## Slide 18: Bias and Variance — The Darts Analogy

**Time**: ~1 min
**Talking points**:

- The darts analogy is the most intuitive way to explain bias-variance.
- Point at each board. "Would you trust a model that is consistently wrong? What about one that is right on average but wildly unpredictable?"
  **Transition**: "Now the same idea as a formula."

---

## Slide 19: Bias-Variance Decomposition — Setup

**Time**: ~2 min
**Talking points**:

- Tell beginners: follow the shape of the argument, not every symbol. The result on the next slide is what matters.
- The letter E means expected value, the long-run average. Adding and subtracting the same thing changes nothing, but it cuts the error into three parts.
  **Transition**: "Now multiply out the square."

---

## Slide 20: Bias-Variance Decomposition — Result

**Time**: ~2 min
**Talking points**:

- This is the key result. Point to each term. Red is how wrong you are on average.
- Blue is how unstable you are. Grey is the floor: no model can beat the noise in the data.
- If beginners look confused: "Total error = how wrong you are on average + how much you wobble + luck."
  **Transition**: "What can we do about each part?"

---

## Slide 21: The Three Terms Explained

**Time**: ~1 min
**Talking points**:

- Summary table. Every model choice is a position between the two.
- More data helps against variance, but it does not help against bias.
  **Transition**: "In real life we have only one training set. How can we see the variance?"

---

## Slide 22: Measuring Bias and Variance

**Time**: ~1 min
**Talking points**:

- Task 2 of Exercise 3.1 prints this table for degrees 1, 3, 6, 10 and 15. Students see the dominant term change from bias to variance.
- The noise value is known because the exercise adds noise with standard deviation 0.2, and 0.2 squared is 0.04.
  **Transition**: "One surprise for the experts, then the remedy."

---

## Slide 23: Double Descent — When the Trade-off Breaks

**Time**: ~1 min
**Talking points**:

- Advanced slide. For beginners: sometimes very big models work better than medium ones, which surprised everyone.
- The models of this module, trees on tables, still show the classical picture.
- Module 7 returns to very large networks.
  **Transition**: "For our models the trade-off is real. How do we control it?"

---

## Slide 24: Regularisation — Why Constrain Your Model?

**Time**: ~1 min
**Talking points**:

- Regularisation is the main tool for controlling bias and variance.
- Lambda is the dial. Turn it up: more bias, less variance.
- Turn it down: less bias, more variance. The analogy for Exercise 3.1: large weights let the curve bend wildly, small weights keep it smooth.
  **Transition**: "There are two famous ways to measure the size of the weights."

---

## Slide 25: L1 vs L2 — Diamond vs Circle

**Time**: ~2 min
**Talking points**:

- Draw it again on the whiteboard and let the ring grow until it touches the shape.
- With two features we see a circle and a diamond. With many features the diamond has many corners, so many weights become zero.
- If beginners look confused: "Ridge turns every volume knob down a little. Lasso switches some of them off."
  **Transition**: "Now the exact formula for Ridge."

---

## Slide 26: Ridge Regression — The Exact Solution

**Time**: ~1 min
**Talking points**:

- Compare with the least squares formula: the only difference is the term lambda times I, the matrix with ones on the diagonal.
- This makes the calculation stable, even when two features carry the same information.
- In Exercise 3.1, w is written as beta and lambda as alpha, the name that scikit-learn uses.
  **Transition**: "Lasso has no such formula."

---

## Slide 27: Lasso — Sparsity and Feature Selection

**Time**: ~1 min
**Talking points**:

- The function S pulls every value towards zero by lambda, and everything smaller than lambda becomes exactly zero.
- That is why Lasso selects features and Ridge does not.
  **Transition**: "Can we have both?"

---

## Slide 28: ElasticNet — Both Penalties

**Time**: ~1 min
**Talking points**:

- Exercise 3.1 keeps alpha at 0.1 and tries five values of l1\_ratio.
- The warning explains a result that puzzles many students: in the exercise Ridge hardly changes for small alphas, while Lasso already drops features.
  **Transition**: "Before we choose a strength: one preparation step."

---

## Slide 29: Put All Features on One Scale First

**Time**: ~1 min
**Talking points**:

- Ask: "If I measure income in cents, did the customer change?" No, but the weight did.
- This is why Exercise 3.1 uses normalize=True and the later exercises use normalize=False.
  **Transition**: "There is a deeper reason why the penalty makes sense."

---

## Slide 30: Regularisation as a Prior Belief

**Time**: ~2 min
**Talking points**:

- Take the logarithm of likelihood times prior, change the sign and multiply by two sigma squared: the Ridge formula appears.
- Task 6 of Exercise 3.1 calculates the implied strength as sigma squared divided by tau squared, with tau squared equal to 1.
- If beginners look confused: "Lambda says how stubborn you are. A stubborn person needs a lot of evidence before a weight may become large."
  **Transition**: "So who decides how stubborn we are? The data can."

---

## Slide 31: Cross-Validation

**Time**: ~1 min
**Talking points**:

- Every row is used for testing exactly once. The mean tells how good the model is.
- The spread tells how much the score depends on luck.
- The picture shows the first three of five rounds.
  **Transition**: "With this tool we can choose lambda without touching the test data."

---

## Slide 32: Choosing the Penalty Strength

**Time**: ~1 min
**Talking points**:

- The sign is negative because scikit-learn always wants a higher score to be better.
- Stratified means that each fold has the same share of positive cases. cross\_val\_score does this by itself for classifiers.
  **Transition**: "Now everything in Kailash."

---

## Slide 33: Kailash Bridge — Regularisation

**Time**: ~1 min
**Talking points**:

- The pipeline splits the data, fills missing values with the median, turns categories into numbers and scales the features.
- to\_sklearn\_input is the bridge from a polars DataFrame to the arrays that scikit-learn expects. The linear models come from scikit-learn, because kailash-ml 0.9 has no engine of its own for them.
- training\_history draws any list of numbers as a line. The exercise uses it for the size of the weights and for the number of features that Lasso keeps.
  **Transition**: "A straight line is easy to control. The strongest models for tables are made of trees."

---

## Slide 34: 3.2 — Gradient Boosting

**Time**: ~30 sec
**Talking points**:

- Boosted trees are the standard strong model for data in tables.
- This lesson builds them step by step: probability, one tree, many trees, then the three libraries.
  **Transition**: "First: from a number to a probability."

---

## Slide 35: Logistic Regression — From Regression to Classification

**Time**: ~1 min
**Talking points**:

- Despite its name, logistic regression is a classification method.
- It gives a probability. The curve is called the sigmoid.
- Boosted trees use the same curve at the end, so remember it.
  **Transition**: "The number before the sigmoid has a name."

---

## Slide 36: Log-Odds — The Raw Score

**Time**: ~1 min
**Talking points**:

- Below zero means less likely than not, above zero means more likely than not.
- Let students convert one value themselves: with p equal to one half, the odds are 1 and the logarithm of 1 is 0.
  **Transition**: "How do we measure whether a probability was good?"

---

## Slide 37: Log Loss — The Price of a Wrong Probability

**Time**: ~1 min
**Talking points**:

- Log loss punishes confident mistakes. That is what we want from a model that names probabilities.
- log is the natural logarithm.
  **Transition**: "Now the building block of the strong models: a tree."

---

## Slide 38: What Is a Decision Tree?

**Time**: ~1 min
**Talking points**:

- The last boxes of the flowchart are called leaves.
- Each leaf gives one prediction: for a number, the average of the training rows in that leaf.
- A single tree is easy to read but unstable.
  **Transition**: "How does the computer find the questions?"

---

## Slide 39: How a Tree Chooses Its Questions

**Time**: ~1 min
**Talking points**:

- Check the example: 1 minus (one sixth squared) minus (five sixths squared) is 0.278. Six tenths of that is 0.167.
- Boosting uses trees that predict numbers, also for yes/no targets, because each tree predicts a correction to the raw score.
  **Transition**: "One tree is unstable. What if we use hundreds?"

---

## Slide 40: Gradient Boosting — The Key Insight

**Time**: ~1 min
**Talking points**:

- This is the most important slide of the lesson.
- A random forest mainly lowers the variance. Boosting mainly lowers the bias.
- The residual is what is still missing: actual value minus prediction so far.
  **Transition**: "Let us do it by hand with three flats."

---

## Slide 41: Boosting by Hand

**Time**: ~2 min
**Talking points**:

- Do the arithmetic together. Tree 1 has one question only. Its right leaf holds flats 2 and 3, and the mean of 0 and 200 is 100.
- Errors: start (200 squared + 0 + 200 squared) divided by 3 is 26,667. After one tree: (100 squared + 50 squared + 150 squared) divided by 3 is 11,667.
  **Transition**: "Why is it called gradient boosting?"

---

## Slide 42: Boosting Is Gradient Descent

**Time**: ~2 min
**Talking points**:

- For the squared error, the direction is exactly the residual of the last slide. That is why both descriptions are the same thing.
- For yes/no targets the first tree starts from the log-odds of the default rate, and each tree adds to the raw score.
- If beginners look confused: "Walk downhill in fog: feel the slope, take a small step, feel again."
  **Transition**: "XGBoost makes each step smarter."

---

## Slide 43: XGBoost — The Breakthrough

**Time**: ~30 sec
**Talking points**:

- Kaggle is a website for machine learning competitions.
- The next four slides explain the first two ideas.
- Sparsity-aware means: at every split XGBoost learns whether rows with a missing value go left or right.
  **Transition**: "What exactly does it minimise?"

---

## Slide 44: XGBoost — Regularised Objective

**Time**: ~1 min
**Talking points**:

- T counts the leaves of a tree, and w is the number that a leaf adds to the raw score.
- Gamma asks a fixed price for every leaf. Lambda is Ridge from lesson 3.1, applied to the leaves.
- So regularisation is now inside the tree itself.
  **Transition**: "To minimise this quickly, XGBoost uses a trick from school mathematics."

---

## Slide 45: XGBoost — 2nd-Order Taylor Expansion

**Time**: ~2 min
**Talking points**:

- The slope tells the direction, the bend tells the length of the step.
- Check: if the model says 0.5, h is 0.25, the largest value. If it is very sure, h is near zero and the row has little influence.
- If beginners look confused: "In a wide valley you can take a big step. In a narrow one you take a small step. The bend tells you which valley it is."
  **Transition**: "Now the lowest point of the parabola."

---

## Slide 46: XGBoost — Optimal Leaf Weight

**Time**: ~1 min
**Talking points**:

- This formula gives the best number for a leaf directly.
- Lambda in the denominator makes the leaf weight smaller, exactly as in Ridge.
- The second formula gives a score for a whole tree: lower is better.
  **Transition**: "With that score we can judge a split."

---

## Slide 47: XGBoost — Split Gain Formula

**Time**: ~2 min
**Talking points**:

- G is the sum of the gradients in a leaf, H the sum of the Hessians.
- The parent leaf has gradient sum zero, because the mean is already the best single prediction. The split still helps a lot.
  **Transition**: "XGBoost looks for good splits. LightGBM looks for fast ones."

---

## Slide 48: LightGBM — Faster on Large Tables

**Time**: ~1 min
**Talking points**:

- A bin is a small range of values. 255 borders are much fewer than 80,000 different incomes.
- Both trees in the picture have the same number of splits. The right one spends them where they help most.
  **Transition**: "Two more tricks from the LightGBM paper."

---

## Slide 49: LightGBM — GOSS and EFB

**Time**: ~1 min
**Talking points**:

- GOSS spends the work on the rows that are still wrong. The multiplication stops the easy rows from being under-counted.
- Exercise 3.2 uses the default, without GOSS.
  **Transition**: "The third library cares most about categories."

---

## Slide 50: CatBoost — Ordered Statistics

**Time**: ~1 min
**Talking points**:

- Example: row 5 is a car loan. Before it there were two car loans, one of them a default. With a = 1 and p = 0.13 the value is (1 + 0.13) / (2 + 1) = 0.38.
- This is the leakage of lesson 3.1 again, only better hidden.
  **Transition**: "Side by side."

---

## Slide 51: XGBoost vs LightGBM vs CatBoost

**Time**: ~1 min
**Talking points**:

- Use the table as a summary, not as a ranking.
- The exercise gives all three the same number of trees, learning rate and depth. That is fair for learning, although each library would like its own settings.
  **Transition**: "Which settings matter most?"

---

## Slide 52: Learning Rate and Number of Trees

**Time**: ~1 min
**Talking points**:

- Learning rate and number of trees belong together: always think of them as a pair.
- subsample draws rows at random for each tree. In LightGBM it works only when subsample\_freq is above zero.
  **Transition**: "How do we know whether more data would help?"

---

## Slide 53: The Learning Curve — Would More Data Help?

**Time**: ~1 min
**Talking points**:

- Do not mix this up with the complexity curve of lesson 3.1. There the horizontal axis was the complexity of the model. Here it is the amount of data.
- This plot answers an expensive question before you spend money on more data.
  **Transition**: "What is a good score for a model that must find 13% defaulters?"

---

## Slide 54: The Confusion Matrix — Why Accuracy Is Not Enough

**Time**: ~1 min
**Talking points**:

- "Positive" does not mean good. It means: the event we look for, here a default.
- Ask which mistake is worse for the bank, and which is worse for the customer.
  **Transition**: "Two questions about the positives."

---

## Slide 55: Precision, Recall, F1

**Time**: ~1 min
**Talking points**:

- Precision asks: when the model raises an alarm, is it right?
- Recall asks: how many of the real cases did it find?
- If you flag everybody, recall is 100% and precision is terrible.
- F1 combines both and is low if either is low.
  **Transition**: "All of this needs a threshold. Can we judge a model without choosing one?"

---

## Slide 56: ROC Curve and AUC

**Time**: ~1 min
**Talking points**:

- A threshold turns a probability into a decision, for example "flag above 0.5".
- The ROC curve shows all thresholds at once. The area under it, the AUC, has a simple meaning: take one random defaulter and one random payer.
- The AUC is the chance that the defaulter has the higher score.
  **Transition**: "When positives are rare, this curve can look too good."

---

## Slide 57: Precision-Recall Curve — When ROC Looks Too Good

**Time**: ~2 min
**Talking points**:

- The PR curve plots precision against recall for all thresholds.
- An AUC-PR of 0.40 sounds poor, but it is three times better than guessing when 13% are positive.
- Exercise 3.2 picks its best model by AUC-PR.
  **Transition**: "These scores judge only the order of customers. Are the probabilities themselves right?"

---

## Slide 58: Brier Score and Log Loss — Judging Probabilities

**Time**: ~1 min
**Talking points**:

- The two pairs can disagree. A model can rank customers well and still give wrong probabilities. Lesson 3.3 repairs that.
- Students often read a higher Brier score as better. Point at the last column.
  **Transition**: "Everything together in the exercise."

---

## Slide 59: Kailash Bridge — Comparing Three Models

**Time**: ~1 min
**Talking points**:

- The test rows do not decide when training stops. If they did, the final scores would look better than they are.
- The scores come from scikit-learn. ModelVisualizer draws them. The exercise also draws a learning curve and a calibration curve for each model.
  **Transition**: "The model ranks well. But defaults are rare. Is that a problem?"

---

## Slide 60: 3.3 — Class Imbalance & Calibration

**Time**: ~30 sec
**Talking points**:

- Class imbalance means that one answer is much rarer than the other.
- Calibration means that the probabilities are honest.
- The two belong together, because most cures for imbalance damage the probabilities.
  **Transition**: "How rare is rare?"

---

## Slide 61: Class Imbalance Is Normal

**Time**: ~1 min
**Talking points**:

- If your data is balanced, you are lucky. The events that matter are usually rare: fraud, illness, default, failure.
- The ratio comes from 0.87 divided by 0.13, which is 6.7.
  **Transition**: "First family: change the data."

---

## Slide 62: SMOTE — Inventing Rare Examples

**Time**: ~1 min
**Talking points**:

- After SMOTE both classes have the same number of rows. Exercise 3.3 prints the counts before and after.
- The function comes from the imbalanced-learn package. It must see only the training rows.
  **Transition**: "It sounds clever. Why does it often fail?"

---

## Slide 63: SMOTE — Why It Often Disappoints

**Time**: ~1 min
**Talking points**:

- The first problem has a technical name: SMOTE assumes that the border between the classes is smooth.
- Do not promise that SMOTE always loses. Say: compare it with the simple baseline, as Exercise 3.3 does.
  **Transition**: "Second family: leave the data alone and change the loss."

---

## Slide 64: Cost-Sensitive Learning

**Time**: ~1 min
**Talking points**:

- Method A uses only the class sizes. Method B uses what the mistakes cost the business. Exercise 3.3 runs both.
- In scikit-learn the same idea is called class\_weight="balanced".
  **Transition**: "A finer idea: give weight to the difficult rows, not to a whole class."

---

## Slide 65: Focal Loss

**Time**: ~1 min
**Talking points**:

- Easy means that the model already gives a high probability to the right answer.
- With many easy payers, their small losses add up and drown the rare defaulters.
- Focal loss turns that sum down. Exercise 3.3 compares five values of gamma, from 0 to 5.
  **Transition**: "LightGBM does not offer this loss. We write it ourselves."

---

## Slide 66: Your Own Loss in LightGBM

**Time**: ~1 min
**Talking points**:

- Check with gamma = 0: slope\_1 becomes p minus 1 and slope\_0 becomes p. That is p minus y, the slope of the log loss.
- The bend here is a simple positive stand-in, not the exact second derivative. Another choice would give somewhat different trees.
- If beginners look confused: "You do not need to derive this. Remember: tell the machine which way is down and how steep it is, and it can learn any goal."
  **Transition**: "Third family: keep the model, change the decision."

---

## Slide 67: Threshold Moving — Let the Costs Decide

**Time**: ~2 min
**Talking points**:

- The result surprises people. If a miss costs a hundred times more than a check, you check almost everyone with any risk.
- This separates two jobs: the model estimates the risk, the business sets the price of the mistakes.
  **Transition**: "So honest probabilities are worth money. What does honest mean?"

---

## Slide 68: What Is Model Calibration?

**Time**: ~1 min
**Talking points**:

- Calibration is about groups, not about one customer.
- For a single customer the loan is paid back or not.
- If you only need the order of the customers, calibration does not matter.
- As soon as you calculate with the probability, it does.
  **Transition**: "We can see it in one picture."

---

## Slide 69: Reliability Diagram

**Time**: ~2 min
**Talking points**:

- Read one point together: go up from 0.6 on the horizontal axis to the red line, then left. The model promised 60%, reality delivered 30%.
- The red shape is typical for a model that was trained with extra weight on the rare class.
  **Transition**: "Why does the red shape appear?"

---

## Slide 70: Why the Cures for Imbalance Bend the Probabilities

**Time**: ~1 min
**Talking points**:

- Check the middle row: 6.7 times 0.13 is 0.871. Divided by 0.871 plus 0.87 it is one half. That is exactly the purpose of the weight: both classes count the same.
- This is why Exercise 3.3 reports AUC-PR and Brier score next to each other.
  **Transition**: "Two tools bend them back."

---

## Slide 71: Platt Scaling

**Time**: ~1 min
**Talking points**:

- Platt scaling, from 1999, is called method="sigmoid" in scikit-learn.
- Two numbers cannot overfit easily, so it works with few rows.
  **Transition**: "What if the bend is not S-shaped?"

---

## Slide 72: Isotonic Regression

**Time**: ~1 min
**Talking points**:

- Isotonic means "same direction". The staircase may stay flat or go up, but never down.
- Exercise 3.8 uses the isotonic method for the final model.
  **Transition**: "One number for the whole picture."

---

## Slide 73: Expected Calibration Error (ECE)

**Time**: ~1 min
**Talking points**:

- ECE is a common summary, but it depends on how you build the groups.
- A model that gives everyone 13% has an ECE near zero and is useless.
- So never report it alone.
  **Transition**: "Put the pieces in order."

---

## Slide 74: Imbalance — What to Try First

**Time**: ~1 min
**Talking points**:

- Practical order: start simple, change one thing at a time, compare with the baseline.
- Let students predict before the exercise which row of the comparison will have the best Brier score.
  **Transition**: "In code."

---

## Slide 75: Kailash Bridge — Calibration

**Time**: ~1 min
**Talking points**:

- The five-fold trick solves the problem of the unseen rows: every correction is learned on rows that this copy of the model has not seen.
- Expected result: the Brier score gets clearly better, the AUC-PR stays about the same.
  **Transition**: "The probabilities are honest now. But can we explain them?"

---

## Slide 76: 3.4 — SHAP, LIME & Fairness

**Time**: ~30 sec
**Talking points**:

- Two halves: first explanation, then fairness.
- Explanation shows what the model does. Fairness asks if it should do that.
  **Transition**: "Why must we explain at all?"

---

## Slide 77: Why Explain a Model?

**Time**: ~2 min
**Talking points**:

- Start with the human question, then the rules. This is teaching material, not legal advice.
- The date of the EU duties was moved in July 2026 from August 2026 to 2 December 2027. Older texts still show the old date.
- The MAS guidelines were issued on 7 October 2026. The first parts take effect on 7 October 2027.
  **Transition**: "Explanations come in two sizes."

---

## Slide 78: Global vs Local Explanations

**Time**: ~1 min
**Talking points**:

- Beginners often mix these up. Global: the restaurant is good in general.
- Local: why is this dish salty? Exercise 3.4 does both: a ranking for all customers, and the reasons for the customer with the highest risk.
  **Transition**: "The quickest global method is already inside the model."

---

## Slide 79: Feature Importance — Quick Answers and Their Traps

**Time**: ~1 min
**Talking points**:

- An income has thousands of different values, a yes/no column has two. So trees find more places to split on income, even when it is not more useful.
- In Exercise 3.4 you compare this chart with the SHAP ranking. The order differs, and that is the lesson.
  **Transition**: "We want a fair share for each feature. Game theory solved this in 1953."

---

## Slide 80: Shapley Values — Sharing Fairly

**Time**: ~2 min
**Talking points**:

- Calculate it together. The extra $10 from working together is shared equally.
- Ask: "What if there were three people?" Then there are six orders. This leads to the problem three slides later.
  **Transition**: "The same as a formula."

---

## Slide 81: Shapley Values — The Formula

**Time**: ~2 min
**Talking points**:

- S is a group of features that are already there.
- The bracket is what feature j adds to this group.
- The fraction in front counts how many orders put exactly this group before j.
- So the formula is the average over all orders, as in our table.
- If beginners look confused: "Stay with Ann and Ben. The formula does the same for forty people."
  **Transition**: "Why this formula and not another one?"

---

## Slide 82: Why Shapley? — The Four Axioms

**Time**: ~1 min
**Talking points**:

- Lloyd Shapley proved this in 1953. Efficiency means that nothing is left over: the shares add up to the prediction.
- Dummy is a useful check: a column that the model never uses must get zero.
  **Transition**: "There is a price."

---

## Slide 83: TreeSHAP — Exact and Fast for Trees

**Time**: ~1 min
**Talking points**:

- TreeSHAP is the reason why SHAP became practical for boosted trees.
- Exercise 3.4 uses shap.TreeExplainer(model) without background data, so it uses the first version.
  **Transition**: "And for models that are not trees?"

---

## Slide 84: KernelSHAP — An Estimate for Any Model

**Time**: ~1 min
**Talking points**:

- KernelSHAP works with any model, because it only asks the model for predictions.
- It needs many of them, so it is slow, and the result is an estimate.
- For trees always use TreeSHAP.
- If beginners look confused: "It tries many teams of features, writes down each result, and finds the shares that fit best."
  **Transition**: "What do the numbers add up to?"

---

## Slide 85: Reading SHAP Values — They Add Up

**Time**: ~2 min
**Talking points**:

- Convert the ends: a raw score of -1.90 is 13%, a raw score of -0.50 is 38%.
- You cannot say "the late payments add 20 percentage points". You can say "they raise the risk, and they are the strongest reason".
- Some versions of the shap library return a list with one entry per class. The exercise handles both forms.
- If beginners look confused: "Start at the average customer. Every feature pushes up or down. You arrive at this customer."
  **Transition**: "From one customer to all customers."

---

## Slide 86: From Local to Global — Mean |SHAP|

**Time**: ~1 min
**Talking points**:

- This is Task 2 of Exercise 3.4. Compare the ranking with the LightGBM chart.
- The warning is the most common mistake in business meetings.
  **Transition**: "The best-known picture shows all rows at once."

---

## Slide 87: Reading a SHAP Summary Plot

**Time**: ~1 min
**Talking points**:

- Go through the three rows slowly. Ask students to say one sentence per row.
- ModelExplainer is a Kailash engine around the shap library. It takes polars DataFrames.
  **Transition**: "One row of this plot, looked at closely, shows a direction."

---

## Slide 88: Dependence — How One Feature Acts

**Time**: ~1 min
**Talking points**:

- Task 3 of Exercise 3.4 calculates this correlation for the top five features and prints the direction.
- The exercise removes missing values before it calculates the correlation.
  **Transition**: "Now the last row of the table: interactions."

---

## Slide 89: SHAP Interaction Values

**Time**: ~1 min
**Talking points**:

- Go back to Ann and Ben. Their joint extra was 10, and each of them received 5. That 5 is the interaction value.
- For Ann, the main effect is 30 and the interaction is 5, together 35.
  **Transition**: "And now the question of the customer: why me?"

---

## Slide 90: SHAP Waterfall — Explaining One Decision

**Time**: ~1 min
**Talking points**:

- Practise the translation: no SHAP numbers, no technical words, the strongest reasons first.
- Task 5 of Exercise 3.4 prints the eight strongest features for the highest and the lowest risk. Turn one of them into such a sentence.
  **Transition**: "There is a second method for one decision. It works quite differently."

---

## Slide 91: LIME — A Straight Line Near One Customer

**Time**: ~1 min
**Talking points**:

- The picture to remember: zoom in on any curve and it looks like a straight line.
- LIME zooms in on one customer. Perturb means: change the values a little at random.
- The coefficients of the line are the explanation.
  **Transition**: "In detail."

---

## Slide 92: LIME — The Algorithm

**Time**: ~1 min
**Talking points**:

- Nearby invented customers count more than distant ones.
- Sigma decides what "nearby" means. If it is too small, there is only noise.
- If it is too large, we describe the whole model and not this customer.
- Omega is a penalty that keeps the line short: the exercise asks for ten features.
  **Transition**: "How far can we trust it?"

---

## Slide 93: LIME vs SHAP

**Time**: ~1 min
**Talking points**:

- Run LIME twice without a fixed random\_state and compare: the order of the features can change.
- LimeTabularExplainer comes from the lime package. Exercise 3.4 skips this step with a message if the package is missing.
  **Transition**: "Two more plots show the shape of an effect for all customers."

---

## Slide 94: Partial Dependence (PDP) and ICE

**Time**: ~1 min
**Talking points**:

- PDP is the average of all ICE lines.
- scikit-learn draws both with PartialDependenceDisplay. The Kailash engines of this version do not include PDP, ICE or ALE.
  **Transition**: "ALE avoids the impossible customers."

---

## Slide 95: Accumulated Local Effects (ALE)

**Time**: ~1 min
**Talking points**:

- PDP teleports people. ALE lets them take one small step.
- Differences also remove the effect of the correlated features, because these stay the same on both sides.
  **Transition**: "Which of all these do I use?"

---

## Slide 96: Explanation — Which Method When?

**Time**: ~1 min
**Talking points**:

- A slide to photograph. For our credit model: TreeSHAP for ranking and single decisions, ALE for the shape.
  **Transition**: "Now we know what the model uses. Is that fair?"

---

## Slide 97: Why Fairness Matters

**Time**: ~1 min
**Talking points**:

- Source: Reuters, 10 October 2018. The data was the problem, not the algorithm.
- A credit model learns from old decisions in the same way.
  **Transition**: "Where does such a bias come from?"

---

## Slide 98: Types of Bias

**Time**: ~1 min
**Talking points**:

- Walk through the four types. The box is the most important point.
- A proxy is a harmless-looking column that carries the protected information.
- Removing the column "race" does not remove race from the data.
- And without it you can no longer check for unfairness.
  **Transition**: "What does fair mean? There are several exact definitions."

---

## Slide 99: Fairness 1: Demographic Parity

**Time**: ~1 min
**Talking points**:

- On the fairness slides the good outcome is approval.
- So Y-hat equals 1 means approved. Example: 60% of the men and 60% of the women are approved.
- This definition looks only at decisions, not at what happened later.
  **Transition**: "The second definition looks at what really happened."

---

## Slide 100: Fairness 2: Equalized Odds

**Time**: ~1 min
**Talking points**:

- Two checks: the approval rate of the good payers in each group, and the approval rate of the later defaulters in each group.
- Both must match. There is a practical problem: we know the true outcome only for people who received a loan.
  **Transition**: "The third definition looks at the probability."

---

## Slide 101: Fairness 3: Calibration in Every Group

**Time**: ~1 min
**Talking points**:

- This is lesson 3.3, applied to each group separately.
- A model can be calibrated on average and still be too high for one group and too low for another.
- Draw one reliability diagram per group.
  **Transition**: "All three sound right. Can we have all of them?"

---

## Slide 102: The Impossibility Theorem

**Time**: ~2 min
**Talking points**:

- Prove it on the board if you like: FPR times (1 - b) is the share of false alarms, and recall times b is the share of true alarms. Precision connects the two.
- Example with precision 0.5 and recall 0.6: for b = 0.10 the FPR is 0.067, for b = 0.20 it is 0.15.
- If beginners look confused: "If two groups really differ, no single rule treats them equally in every sense. You must decide which sense is important."
  **Transition**: "A simple first check comes from employment law."

---

## Slide 103: Disparate Impact — The 80% Rule

**Time**: ~1 min
**Talking points**:

- Disparate impact means that a rule that looks neutral hits one group harder.
- The rule is a first alarm and not a proof. A ratio above 0.8 does not make a model fair.
- Use it in Singapore as a rule of thumb only: it is not a Singapore legal limit.
  **Transition**: "What does the exercise show us?"

---

## Slide 104: Auditing Protected Attributes with SHAP

**Time**: ~1 min
**Talking points**:

- Read the sign: a positive mean SHAP value means that the model raises the risk for this group because of this column.
- The values are category codes, for example 0 and 1. Look up in the data which group has which code.
  **Transition**: "So we also count decisions."

---

## Slide 105: Measuring Fairness in the Decisions

**Time**: ~1 min
**Talking points**:

- This step is not in Exercise 3.4. The model card of Exercise 3.8 says honestly that disparate impact testing has not been done yet. This is how to do it.
- Module 2 gives you the tool for the last line: a bootstrap confidence interval for each rate.
  **Transition**: "And if we find a difference?"

---

## Slide 106: Reducing Bias — Three Places to Act

**Time**: ~1 min
**Talking points**:

- A is the group and Y is the outcome. If both were independent, the share of the pair would be the product of the two shares.
- There is no method that repairs everything. Often the honest answer is better data.
  **Transition**: "Put it into a routine."

---

## Slide 107: A Routine for a Fairness Audit

**Time**: ~1 min
**Talking points**:

- Steps 1 to 3 analyse, steps 4 and 5 repair, steps 6 and 7 keep it under control.
- Step 1 is not a technical step. Do it together with the people who know the law and the customers.
  **Transition**: "The code for the explanation part."

---

## Slide 108: Kailash Bridge — Explaining the Credit Model

**Time**: ~1 min
**Talking points**:

- Both ways use the same library. The exercise uses shap directly, because it also needs the interaction values.
- train\_features and test\_features are polars DataFrames that hold only the feature columns.
  **Transition**: "We have a good, honest and explained model. It still lives in one long script. That is the next problem."

---

## Slide 109: 3.5 — Workflow Orchestration

**Time**: ~30 sec
**Talking points**:

- Orchestration means that the steps are started in the right order and pass their results on, like a conductor with an orchestra.
  **Transition**: "What is wrong with my notebook?"

---

## Slide 110: Why Workflows?

**Time**: ~1 min
**Talking points**:

- Notebooks are good for exploring. Ask: "Who has a notebook that works only if you run the cells in a certain order?"
- WorkflowBuilder does not start anything by itself at a certain time.
- For that you use the scheduler of your computer.
  **Transition**: "A workflow is a small picture."

---

## Slide 111: Nodes and Connections

**Time**: ~1 min
**Talking points**:

- Exercise 3.5 builds exactly this picture.
- Acyclic means: without circles. If A waits for B and B waits for A, nobody can start.
  **Transition**: "The same picture as code."

---

## Slide 112: WorkflowBuilder — Your First Workflow

**Time**: ~2 min
**Talking points**:

- A PythonCodeNode runs Python code. What the code puts into the variable result is its output.
- The second node receives the dictionary under the name previous, because the connection says so.
  **Transition**: "What does execute give back?"

---

## Slide 113: LocalRuntime — Executing Workflows

**Time**: ~1 min
**Talking points**:

- execute() is a normal call, without await. It returns two things: the outputs of all nodes, and an ID for this run.
- If the last node of a branch fails, the run can still finish.
- Then the entry of that node contains "failed": True.
- So check the results.
  **Transition**: "Real steps need real libraries. There are two ways to write a node."

---

## Slide 114: Two Ways to Write a Python Node

**Time**: ~1 min
**Talking points**:

- The parameter names of the function are the inputs of the node. What it returns is the output called result.
- If a program stops with a memory error after a workflow, this limit is the first suspect.
  **Transition**: "If you need the same step in many workflows, make your own node type."

---

## Slide 115: Custom Nodes — Your Own Building Block

**Time**: ~2 min
**Talking points**:

- A class with two methods. get\_parameters names the inputs, run does the work and returns a dictionary.
- The decorator register\_node makes the class known, so that add\_node finds it by its name.
- This node checks the 80% rule of lesson 3.4 inside the pipeline.
- If beginners look confused: "It is a machine with labelled slots: these things go in, that thing comes out."
  **Transition**: "Now the workflow can also decide."

---

## Slide 116: SwitchNode — A Quality Gate

**Time**: ~1 min
**Talking points**:

- The condition is one field, one operator and one value.
- To check several things, let evaluate return one field such as passed, and test that field.
- We meet the same gate again in lesson 3.7, there as normal Python code.
  **Transition**: "Which other jobs look like this?"

---

## Slide 117: Pipelines You Will Meet

**Time**: ~30 sec
**Talking points**:

- Four pipelines cover most needs. They share steps: training and prediction must prepare the data in the same way, otherwise the model sees different data in production.
- ETL means extract, transform, load.
  **Transition**: "What does Exercise 3.5 do with all this?"

---

## Slide 118: Kailash Bridge — From Script to Workflow

**Time**: ~1 min
**Talking points**:

- Every function has one parameter called data and returns plain data.
- The for loop is only a short way to write four add\_node\_instance calls and three add\_connection calls.
  **Transition**: "When the program ends, the results are gone. So the exercise saves them."

---

## Slide 119: Saving the Scores — a First Look

**Time**: ~1 min
**Talking points**:

- Task 2 of Exercise 3.5 describes the tables, Task 4 saves the scores, Task 5 writes the signature, Task 6 reads the rows back.
- Do not explain everything now. Students should recognise the four names when they meet them in the exercise.
- The code is shortened: the table in the exercise has more columns. The score 0.41 is an example.
- If beginners look confused: "Think of a notebook in a drawer: open it, write one line, read it again."
  **Transition**: "Now the same tools slowly, one at a time."

---

## Slide 120: 3.6 — DataFlow & Persistence

**Time**: ~30 sec
**Talking points**:

- Persistence means that data survives the end of the program.
- SQL is the language of databases. DataFlow writes it for you.
  **Transition**: "Why bother?"

---

## Slide 121: Why Persistence?

**Time**: ~1 min
**Talking points**:

- Ask who can still say which settings gave the best result last month.
- Exercise 3.6 answers these questions with a small database file on your own computer.
  **Transition**: "First we describe one row."

---

## Slide 122: DataFlow — One Class, One Table

**Time**: ~2 min
**Talking points**:

- The line with @ is a decorator. It hands the class to DataFlow, which creates the table and the functions for it.
- The type and an optional default value are all you need.
- For SQLite give the full path of the file.
  **Transition**: "Now four actions with one row."

---

## Slide 123: Create, Read, Update, Delete

**Time**: ~2 min
**Talking points**:

- json.dumps turns a dictionary into text, json.loads turns it back. This way any set of settings fits into one column.
- update changes only the columns you name.
  **Transition**: "Saving is easy. The value is in the questions you can ask later."

---

## Slide 124: Asking Questions of Your Runs

**Time**: ~1 min
**Talking points**:

- This is Task 4 and Task 5 of Exercise 3.6: compare four runs, then mark the best one as a candidate for production.
- Marking a candidate is only a note in your own table. The official stage of a model lives in the ModelRegistry, lesson 3.7.
  **Transition**: "A run has ten important features. Where do they go?"

---

## Slide 125: Two Tables That Belong Together

**Time**: ~1 min
**Talking points**:

- The numbers and names in the tables are examples.
- Joining means: use the id from one table to look into the other. Here we do it with two short queries.
  **Transition**: "All these calls say await. Why?"

---

## Slide 126: async and await — Do Not Stare at the Pot

**Time**: ~2 min
**Talking points**:

- A function with async def may pause. The word await marks the places where it pauses until an answer comes.
- Async does not make one call faster. It lets the waiting times overlap.
- In a script you start everything with asyncio.run(main()).
- In a notebook you can write await directly.
  **Transition**: "And a connection must be opened and closed."

---

## Slide 127: Open, Use, Close

**Time**: ~1 min
**Talking points**:

- Every asyncio.run starts a new event loop, the part of Python that manages the waiting. That is why the exercise calls initialize at the start of each function.
- You can also write with DataFlow(url) as db. Then DataFlow closes the connections at the end of the block, and you do not call db.close() yourself.
  **Transition**: "You already know other engines that save things. Which one is for what?"

---

## Slide 128: Which Engine Stores What?

**Time**: ~1 min
**Talking points**:

- The three ML engines do not use DataFlow. They create their own tables through a ConnectionManager. Both can point to the same database.
- Do not build your own model table with stages if the registry already does it.
  **Transition**: "Four hand-made settings are a start. How do we find the best one?"

---

## Slide 129: 3.7 — Hyperparameter Search & Registry

**Time**: ~30 sec
**Talking points**:

- Two topics that belong together: finding the best model and managing it afterwards.
  **Transition**: "What are these settings?"

---

## Slide 130: Hyperparameters — Settings You Choose

**Time**: ~1 min
**Talking points**:

- Parameters are learned from data, for example the weights of Ridge or the leaves of a tree.
- Hyperparameters are chosen by you before training, for example the strength alpha or the number of trees.
- We already met them in lessons 3.1 and 3.2.
  **Transition**: "The simplest way to choose: try everything."

---

## Slide 131: Grid Search and Random Search

**Time**: ~1 min
**Talking points**:

- Point at the first picture: 20 points, but only five different positions across and four down. The text next to it uses a slightly larger grid, 5 by 5.
- The calculation: 3,125 times 5 is 15,625 minutes, and a day has 1,440 minutes.
  **Transition**: "How can a search learn?"

---

## Slide 132: Bayesian Optimisation — Learning from Past Trials

**Time**: ~1 min
**Talking points**:

- The word Bayesian comes from updating a belief after every result, as in Module 2.
- Each trial makes the picture of good and bad settings clearer.
  **Transition**: "The picture in its memory is called a surrogate."

---

## Slide 133: The Surrogate — A Cheap Stand-In

**Time**: ~1 min
**Talking points**:

- Kailash uses the library Optuna for this search.
- Its default method is called TPE. TPE does not use a Gaussian process.
- It compares where the good trials lie with where the bad trials lie.
- The idea of the slide is the same: learn from past trials, then choose the next one.
  **Transition**: "The surrogate knows two things: the expected score and its own doubt. How do we choose the next trial?"

---

## Slide 134: Expected Improvement — Explore or Exploit?

**Time**: ~2 min
**Talking points**:

- A function that gives a value to the next trial is called an acquisition function. Expected improvement is the best-known one.
- A result below the best score costs nothing: we simply keep the old settings. That is why the formula has a maximum with zero.
- If beginners look confused: "A chef cooks the favourite dish most evenings, and tries something new when it could be much better."
  **Transition**: "In Kailash we only describe the space."

---

## Slide 135: SearchSpace — Describe What to Try

**Time**: ~1 min
**Talking points**:

- The exercise searches nine settings at the same time.
- Check: the range from 0.01 to 0.5 is 0.49 wide, and the first step is 0.01 wide. That is 2%.
- Give wide but sensible ranges. If the best value lies at the edge, make the range larger and search again.
  **Transition**: "Now let it run."

---

## Slide 136: Kailash HyperparameterSearch

**Time**: ~2 min
**Talking points**:

- This exercise keeps customer\_id in the table. So two columns are not features: customer\_id and default. The pipeline looks for the first column that is neither a feature nor the entity id, and takes it as the target. That is why the leaking column must be dropped before.
- Other strategies are "grid", "random" and "successive\_halving". Successive halving gives many settings a little training and keeps the better half.
- The test rows are not in data. They must not help to choose the settings, because the promotion test later needs them.
- The pipeline also puts every trial into the registry, each under its own name with the ending \_trial_ and a number.
  **Transition**: "What do we look at when it is finished?"

---

## Slide 137: Reading the Search Result

**Time**: ~1 min
**Talking points**:

- The points in the picture are invented.
- The best of 20 scores is a little too good, because we picked the luckiest one. The test rows give the honest number.
  **Transition**: "We have the best settings. We train the final model. And where do we put it?"

---

## Slide 138: Model Versions — No More "final_v2_fixed"

**Time**: ~30 sec
**Talking points**:

- Everybody has a folder like the one on the left.
- A registry gives each saved model a version number and a stage, and it remembers the reason for each promotion.
  **Transition**: "What do the stages mean?"

---

## Slide 139: Model Lifecycle

**Time**: ~1 min
**Talking points**:

- A gate is a check that must be passed. In the registry you may go from staging directly to production, as Exercise 3.7 does.
- The shadow stage is only a label: you must write the code that sends real requests to the shadow model.
  **Transition**: "Now we register our model."

---

## Slide 140: Kailash ModelRegistry — Register

**Time**: ~1 min
**Talking points**:

- All methods of the registry need await.
- In Exercise 3.7, best\_score comes from the second test of the best settings, not from the search.
- For a score where lower is better, such as Brier, write MetricSpec(name="brier", value=0.09, higher\_is\_better=False).
- list\_models gives only the names and the newest version number. For the stage use get\_model\_versions.
  **Transition**: "The person who uses the model must know what to send in."

---

## Slide 141: ModelSignature — The Contract

**Time**: ~1 min
**Talking points**:

- Exercise 3.5 already defines a signature, and you can pass it to register\_model with signature=.
  **Transition**: "Now the door to production."

---

## Slide 142: Promotion — The Quality Gate

**Time**: ~1 min
**Talking points**:

- Choose the limit before you see the result. Otherwise you will find a reason to accept every model.
- The reason is stored with the version. In a year somebody will be glad to read it.
- When a new version goes to production, the old production version is archived automatically.
  **Transition**: "And if the new model behaves badly?"

---

## Slide 143: Rollback — The Way Back

**Time**: ~1 min
**Talking points**:

- Rollback means: go back to the version before.
- There is no single function for it, but two promotions do the job.
- Put them into one function and test it.
  **Transition**: "All pieces are on the table. Now we put them together."

---

## Slide 144: 3.8 — Production Pipeline Capstone

**Time**: ~30 sec
**Talking points**:

- A capstone is the last stone that holds the others together.
- This lesson adds three new ideas: the experiment record, the model card and conformal prediction.
  **Transition**: "The whole way in one picture."

---

## Slide 145: The ML Pipeline — End to End

**Time**: ~1 min
**Talking points**:

- Follow the arrows and ask for each box: what goes wrong if we skip it?
- The red line is important. A pipeline is a circle and not a road with an end.
  **Transition**: "The lowest box remembers. What should we record?"

---

## Slide 146: ExperimentTracker — The Diary of the Model

**Time**: ~1 min
**Talking points**:

- You know the tracker from Module 2. New is that it shares its connection with the registry.
- async with closes the run for you. If an error happens inside, the run is marked as failed.
  **Transition**: "Could somebody else build exactly this model again?"

---

## Slide 147: Reproducibility

**Time**: ~1 min
**Talking points**:

- A check by a bank or an auditor can come years later.
- Fix the random seed, note the version of code and data, and keep the lock file.
- Even then, tiny differences between computers are possible.
  **Transition**: "Numbers are for engineers. Everybody else needs a page of text."

---

## Slide 148: Model Cards

**Time**: ~1 min
**Talking points**:

- Think of the leaflet in a box of medicine: what is it for, who should not take it, what are the side effects.
- The rows Factors and Ethical Considerations need the fairness table of lesson 3.4.
  **Transition**: "The card of our own model."

---

## Slide 149: Model Card Example — Our Credit Model

**Time**: ~1 min
**Talking points**:

- This is the shortened card of Exercise 3.8. The program fills in the numbers by itself, so that the card cannot differ from the model.
- Ask: would you let this model decide about real people? According to its own card: no.
  **Transition**: "One thing is missing on the card: how sure is the model about one single customer?"

---

## Slide 150: Conformal Prediction — An Honest "I Do Not Know"

**Time**: ~2 min
**Talking points**:

- This is what was missing in the opening case: a number that says how wrong the prediction can be.
- For a price, the set becomes an interval, for example from $430,000 to $570,000.
- The technical name of the condition is exchangeability.
- If beginners look confused: "A weather forecaster who says: sun, or maybe rain. That is less precise, but more honest."
  **Transition**: "The method has four short steps."

---

## Slide 151: Conformal Prediction — Step by Step

**Time**: ~2 min
**Talking points**:

- The score is high when the model was wrong. So q-hat tells how wrong the model usually is.
- If q-hat is below 0.5, some sets can be empty. Then Exercise 3.8 takes the more probable answer.
- The value 0.62 is an example.
  **Transition**: "We promised 90%. Did we keep it?"

---

## Slide 152: Did We Keep the Promise?

**Time**: ~1 min
**Talking points**:

- Do this calculation with the output of Exercise 3.8: it needs one more line for each class.
- The guarantee is about the average. It promises nothing for one class, one group or one person.
  **Transition**: "One more look at the model itself: is it too simple or too complex?"

---

## Slide 153: Last Check — Simple or Complex?

**Time**: ~1 min
**Talking points**:

- Scores here are AUC-PR: higher is better.
- Let the class give a diagnosis for each row before you show the last column.
  **Transition**: "Good scores are not the only test a model should pass."

---

## Slide 154: Testing ML Systems

**Time**: ~1 min
**Talking points**:

- The fourth and the fifth row are special for machine learning.
- A model with a good AUC can still learn nonsense for some customers.
- Write each of these tests as a few lines of Python and run them before register\_model.
  **Transition**: "Everything together, as in Exercise 3.8."

---

## Slide 155: Kailash Bridge — The Whole Pipeline

**Time**: ~1 min
**Talking points**:

- The numbers on the right show the lesson of each line. Nothing here is new.
- The gate is the one from Exercise 3.8. The target for the coverage is 0.90, and a little less can be chance. If the check fails, the model stays in staging.
- Exercise 3.8 does not repeat SHAP. Add it as an extra task.
  **Transition**: "Let us look back at the engines."

---

## Slide 156: Theory → Engine — Map of the Day

**Time**: ~1 min
**Talking points**:

- This is the slide to keep open during the lab.
- For some topics kailash-ml 0.9 has no engine yet. There the exercises use the well-known open-source library directly.
  **Transition**: "Here is what you will do."

---

## Slide 157: Lab Setup

**Time**: ~1 min
**Talking points**:

- Every exercise runs from top to bottom without the others, so students can start anywhere. The order of the lessons is still the best one.
- About half of the code is given. The gaps are method calls and settings.
  **Transition**: "Before you start, two questions to discuss."

---

## Slide 158: Discussion: The Postcode

**Time**: ~2 min
**Talking points**:

- Give the room three minutes. There are several good answers.
- Points that should come up: measure the decisions per group first; compare the model with and without postcode; ask what postcode stands for, for example the distance to work; do not decide alone.
- Our credit data has no postcode, but it has a region.
  **Transition**: "A second case, about probabilities."

---

## Slide 159: Discussion: Two Models

**Time**: ~1 min
**Talking points**:

- Invented numbers. The usual answer: calibrate A and compare the Brier scores again, because calibration hardly changes the AUC.
- If the task is only to call the 100 riskiest customers, the probabilities do not matter.
- Other arguments for B: easier to explain, faster, fairer. Ask for the evidence.
  **Transition**: "What should everybody take home?"

---

## Slide 160: Synthesis — Three Levels

**Time**: ~1 min
**Talking points**:

- Read one box at a time. Ask one student per box which sentence surprised them most.
  **Transition**: "Back to the first story."

---

## Slide 161: Back to the Opening Case

**Time**: ~1 min
**Talking points**:

- We do not know whether these tools would have saved the business. The point is that somebody must ask these questions before the money is spent.
  **Transition**: "Your toolbox after today."

---

## Slide 162: Kailash Engines After Module 3

**Time**: ~30 sec
**Talking points**:

- Compare it with the map from the start of the day.
- Later modules use WorkflowBuilder and the registry without explaining them again.
  **Transition**: "What comes next?"

---

## Slide 163: Preview — Module 4

**Time**: ~1 min
**Talking points**:

- Supervised learning needs labels, and labels are expensive. Module 4 starts without them.
- NLP means natural language processing: working with text.
  **Transition**: "And the quiz."

---

## Slide 164: Assessment Preview

**Time**: ~1 min
**Talking points**:

- Read two or three examples aloud. The quiz covers all eight lessons.
- For the code questions: read the code line by line, and say for each line what it needs and what it gives back.
  **Transition**: "Thank you."

---

## Slide 165: Module 3 Complete

**Time**: ~30 sec
**Talking points**:

- Close with one last question: "Your model is 95% accurate. A colleague asks whether it can go live. What do you ask first?"
- Collect three answers. Then start the lab: exercises 1 to 8 of Module 3.
