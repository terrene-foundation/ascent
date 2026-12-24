# Module 2: Feature Engineering & Experiment Design — Speaker Notes

Total time: ~177 minutes (3 hours), with the pauses for questions and without the lab

One entry for each slide, in the same order as the deck.

---

## Slide 1: Module 2

**Time**: ~30 sec
**Talking points**:

- Open with the provocation — let it sink in.
- "By the end of today, you will understand exactly how a perfectly-looking feature can destroy a model, and how to prevent it."
- If beginners look confused: this sets up why we care about feature quality.
- If experts look bored: hint that we will go deep into point-in-time correctness and causal inference.
  **Transition**: "Let us start by recapping where we left off."

---

## Slide 2: Recap: Where We Are

**Time**: ~1.5 min
**Talking points**:

- Quick recap — students should remember these engines. If beginners look lost, remind them: "DataExplorer is the engine that profiles your data automatically."
- If experts look bored: "Today we go from exploratory to engineered features."
- "In Module 1, you learned to SEE data. Now you will learn to REASON about it."
- Do not linger here — the audience remembers M1. This is orientation, not review.

---

## Slide 3: Module 1 Engines — Cumulative Map

**Time**: ~30 sec
**Talking points**:

- Show the cumulative map — this builds session by session.
- "By the end of this programme, this map will have 13 engines. Today we add 4 more."

---

## Slide 4: What Is New Today

**Time**: ~30 sec
**Talking points**:

- Two big pillars today.
- "Feature engineering is about making your data better BEFORE you train a model. Experiment design is about proving that something CAUSED a change, not just correlated with it."
- "Two halves of the same coin. Statistics tells you whether your experiment worked. Feature engineering determines whether your model has the right inputs."

---

## Slide 5: Module 2 Roadmap

**Time**: ~30 sec
**Talking points**:

- "This is a big module — we cover the two most impactful skills in applied ML. Andrew Ng famously said that better features matter more than better algorithms. And experiment design is how you prove your model actually works."

---

## Slide 6: Three Depth Layers — How to Follow

**Time**: ~30 sec
**Talking points**:

- Remind students they can self-navigate.
- "If a blue slide feels overwhelming, skip it — you will still follow the green slides perfectly. If the green slides feel too basic, jump to the purple callouts."
  **Transition**: "Let me tell you the story that motivates everything we do today."

---

## Slide 7: Opening Case: The Feature That Killed a Clinical Trial

**Time**: ~2 min
**Talking points**:

- Say first that the story is invented and its numbers are examples. Tell it slowly. Let the cost sink in.
- "This story is invented, but the mistake in it is common. Feature leakage is one of the most expensive mistakes in applied ML. By the end of today, you will know exactly how to detect and prevent it."
- If beginners look confused: "Think of it like taking a test where someone accidentally left the answer key on the desk."
- If experts look bored: "We will formalize point-in-time correctness and show how FeatureStore helps: it can return each feature as it was known on a given date."
- Pause after the reveal. Let the audience guess.
- If beginners look confused: "Imagine predicting whether a student will fail the exam, but one of your inputs is 'what grade they received.' That information does not exist at prediction time."

---

## Slide 8: The Leakage Timeline

**Time**: ~1.5 min
**Talking points**:

- Walk through the timeline step by step.
- "Notice how the blood test happens AFTER treatment begins. But the model was trained on data that included this information. So it was cheating."
- Key insight: suspiciously high accuracy is a WARNING, not a success.
- "At prediction time, you can only use information that EXISTED at that moment."

---

## Slide 9: Why This Module Matters

**Time**: ~1.5 min
**Talking points**:

- "Andrew Ng has said repeatedly: spend 80% of your time on data and features, 20% on algorithms. Most teams do the opposite."
- If experts look bored: "Feature stores exist because manual discipline fails at scale. We will see exactly how."
- Kailash bridge: "FeatureStore can return features as they were known on a given date: pass as_of. It cannot tell whether a stored value was computed from future data. That check is yours."
  **Transition**: "Let us build the vocabulary first."

---

## Slide 10: A. What Is a Feature?

**Time**: ~1.5 min
**Talking points**:

- Start from absolute zero.
- "If you have a spreadsheet of houses with columns for size, number of bedrooms, and price — size and bedrooms are features. Price is what you are predicting."
- If experts look bored: "We will formalise this with FeatureSchema shortly."
- "Target = what you predict. Features = the inputs that help you predict it."
- If beginners look confused: "In the HDB case, the target is resale price. Everything else — area, town, floor level — are features."

---

## Slide 11: Features: A Visual Example

**Time**: ~1.5 min
**Talking points**:

- Point at the table.
- "The coloured column is the target — what we predict. Every other column is a feature. The model's job is to learn the relationship between features and target."
- If beginners look confused: "Think of features as clues and the target as the answer."

---

## Slide 12: Feature Types

**Time**: ~1.5 min
**Talking points**:

- "Each type requires different treatment. You cannot feed the word 'Tampines' directly into a mathematical model — you need to convert it to numbers. That is what feature engineering does."
- If experts look bored: "We will cover every encoding method and when each fails."

---

## Slide 13: Feature Quality: What Makes a Good Feature?

**Time**: ~1.5 min
**Talking points**:

- "A feature that perfectly predicts the target is suspicious — it might be leaking. A feature that correlates 0.99 with another feature is redundant — keep one, drop the other."
- If beginners look confused: "Think of features like witnesses in court. You want witnesses who saw different things, not witnesses who all saw the same thing."

---

## Slide 14: The Feature Engineering Spectrum

**Time**: ~1.5 min
**Talking points**:

- "In 2026, the state of the art for tabular data is still manual + automated feature engineering with gradient boosting. Deep learning wins for images, text, and audio — but for spreadsheet-like data, features you engineer by hand still matter enormously."

---

## Slide 15: Why Features Matter More Than Algorithms

**Time**: ~1.5 min
**Talking points**:

- "If you take away one thing from today: spend more time on your features, less time trying different algorithms. A logistic regression with great features will beat a neural network with bad features."
- Cooking analogy: "The algorithm is your recipe. The features are your ingredients. Even the best chef cannot make a great meal from spoiled ingredients."

---

## Slide 16: Raw Data vs Engineered Features

**Time**: ~1 min
**Talking points**:

- "Look at the difference. Raw data has dates as strings, town names, flat types. The model cannot use any of that directly. Engineered features extract the signal: remaining lease years, whether it is a mature estate, recent price trends."
- If beginners look confused: "This is like translating from English to the language the model speaks: numbers."
- "Each engineered feature captures domain knowledge that the raw data does not contain."

---

## Slide 17: The Feature Engineering Workflow

**Time**: ~1.5 min
**Talking points**:

- "This is the workflow you will follow in every ML project. Step 1 is the most important — and it is the one no tool can fully automate. Domain knowledge is your superpower."

---

## Slide 18: Feature Contracts: Declaring What You Expect

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Feature contracts are like data types in programming. They catch errors early instead of late. This is especially important in teams where multiple people create features."
- If beginners look confused: "Think of it like a form that rejects invalid entries."
- If experts look bored: "This is the typed, versioned feature definition that FeatureStore records with the data."
- "Feature contracts ensure everyone uses the same definition. No ambiguity."

---

## Slide 19: Feature Engineering in Kailash

**Time**: ~30 sec
**Talking points**:

- "This is your Kailash map for today. Every concept we learn will connect back to one of these engines."
- Quick bridge slide — move on.
  **Transition**: "Now that you know what a feature is, let us make better ones."

---

## Slide 20: B. Feature Transformation

**Time**: ~30 sec
**Talking points**:

- Section header.
- "This is the largest section of today's module. We will go through every major transformation technique, with the math for each, and when to use each one."

---

## Slide 21: Numeric Scaling: Why Scale at All?

**Time**: ~1.5 min
**Talking points**:

- "Scaling does not change the information in your data — it changes the representation so that algorithms treat all features equally."
- If beginners look confused: "Imagine measuring one thing in millimetres and another in kilometres — the model thinks the millimetre feature is more important just because the number is bigger."

---

## Slide 22: Scaling Methods: Standardization (Z-Score)

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Z-score standardization is the most common scaling method. It centres data at zero and scales by spread. After standardization, a value of +2 means 'two standard deviations above average'."
- Walk through an example: if mean price is $500k and std is $200k, a $700k flat has z = (700-500)/200 = 1.0.

---

## Slide 23: Scaling Methods: Min-Max, Robust, MaxAbs

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "If you have outliers, use Robust. If you need [0,1] range, use Min-Max. If your data is mostly zeros with a few non-zero values (sparse), use MaxAbs."
- If experts look bored: "Robust scaling is essentially the same as standardisation but with median and IQR replacing mean and std — giving breakdown point of 25%."

---

## Slide 24: Power Transforms: Box-Cox and Yeo-Johnson

**Time**: ~2 min (THEORY)
**Talking points**:

- "Many real-world features — like income, house prices, transaction amounts — are right-skewed. Power transforms pull in the long tail and make the data more symmetric."
- If beginners look confused: "Do not memorise the formula. Remember: skewed data -> power transform -> more symmetric."
- If experts look bored: "The optimal lambda is found via profile likelihood. In practice, Yeo-Johnson almost always works and handles zeros and negatives."

---

## Slide 25: Log and Quantile Transforms

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Log transform is the most common — if you have prices or counts, try log first. Quantile transform is the nuclear option — forces everything into a bell curve, but at the cost of losing outlier information."
- If experts look bored: "Quantile transform is non-parametric and handles multimodal distributions, but beware of information loss and overfitting on small datasets."

---

## Slide 26: Categorical Encoding: The Challenge

**Time**: ~1.5 min
**Talking points**:

- "This is one of the most important practical skills in ML. Wrong encoding is silent — the model trains fine but learns the wrong thing. We will go through every method so you know exactly when to use each one."

---

## Slide 27: One-Hot Encoding

**Time**: ~1.5 min
**Talking points**:

- "One-hot is the safest default for low-cardinality categorical data. Each category gets its own column — 1 if present, 0 if not. No false ordering."
- Tip: "Drop one column to avoid the dummy variable trap (perfect multicollinearity)."

---

## Slide 28: Ordinal, Binary, and Frequency Encoding

**Time**: ~1 min (THEORY)
**Talking points**:

- "Binary encoding is a clever compromise between one-hot (too many columns) and ordinal (false ordering). It uses binary representation — 5 columns can represent 32 categories."
- If experts look bored: "Frequency encoding works well with tree-based models because they can split on the frequency threshold."

---

## Slide 29: Target Encoding

**Time**: ~2 min (THEORY)
**Talking points**:

- "Target encoding is powerful for high-cardinality categoricals but it is the most dangerous encoding method. Without regularisation, you are literally using the answer to create the question."
- Walk through the smoothing formula next slide.
- "1,000 postcodes. One-hot creates 1,000 columns. Target encoding replaces each with the mean target — but naive encoding overfits."

---

## Slide 30: Target Encoding: Smoothing and Regularisation

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "The smoothing parameter m is like a prior sample size. Setting m=30 means you need at least 30 observations in a category before you start trusting its own mean over the global mean."
- If experts look bored: "For 3+ categories, James-Stein has a lower total squared error than using each category's own mean (Stein's paradox)."
- "A postcode with 3 observations at S$800K is unreliable. Shrink toward the global mean. A postcode with 3,000 keeps its own mean."
- "This is exactly the Bayesian posterior mean under a Normal-Normal model."
- If beginners look confused: "Categories with few examples get unreliable estimates. Shrinkage pulls them toward the overall average, which is more stable."

---

## Slide 31: Leave-One-Out and CatBoost Encoding

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "LOO helps but does not fully solve leakage. CatBoost encoding is the state of the art — it processes data in order and only uses previously seen rows, which prevents any target leakage."
- If experts look bored: "CatBoost uses random permutations of the data order to reduce variance from the ordering."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 32: Weight of Evidence (WoE) Encoding

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "WoE comes from the banking industry where it has been a regulatory standard for decades. It directly measures how much each category separates events from non-events."
- If experts look bored: "IV = sum of (Distribution of Events - Distribution of Non-Events) \* WoE across all categories. It is the symmetrised KL divergence between the event and non-event distributions."

---

## Slide 33: Hash Encoding

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Hash encoding is the go-to for production systems with millions of categories. It is the backbone of many recommendation systems."
- If experts look bored: "The feature hashing trick (Weinberger et al., 2009) uses signed hashes to reduce collision bias."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 34: Encoding Decision Guide

**Time**: ~1 min
**Talking points**:

- "This is your cheat sheet. Photograph it. When you encounter a categorical feature, look up the cardinality, check what model you are using, and pick the right encoding."
- Keep this slide up during labs.

---

## Slide 35: Temporal Feature Engineering

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Temporal features are the most powerful feature type for any time-series or event-based problem. But they are also the easiest place to introduce leakage."
- If beginners look confused: "Lag features answer 'what happened last month?' Rolling features answer 'what has the trend been?'"

---

## Slide 36: Cyclical Encoding: Why sin/cos?

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "If you encode hour as a simple number (0-23), the model thinks midnight (0) and 11pm (23) are far apart. But they are one hour apart! Sin/cos encoding wraps the number line into a circle."
- Draw a clock on the board.

---

## Slide 37: Fourier Features for Seasonality

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Fourier features are how Prophet and other forecasting tools model seasonality. They decompose complex periodic patterns into a sum of simple sine and cosine waves."
- If experts look bored: "For irregular time series, consider using wavelet features instead of Fourier."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 38: Interaction Features

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Interaction features are where domain knowledge shines. Price-per-square-metre is more informative than price and area separately. The model can learn this on its own with enough data, but giving it the ratio directly is faster and more robust."
- If experts look bored: "Tree-based models learn interactions implicitly through sequential splits, but explicit interactions still help linear models enormously."
- Interaction: floor area matters MORE in central locations. Multiply features together.
- Polynomial: diminishing returns on floor area. Square and log transforms.

---

## Slide 39: Binning (Discretisation)

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Binning is a trade-off: you lose fine-grained information but gain robustness and interpretability. Decision tree-based binning is the most principled approach because it uses the target to find meaningful thresholds."

---

## Slide 40: Missing Value Indicators as Features

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "If you just impute missing values without recording which values were missing, you lose information. The fact that income is missing might be the most predictive feature."
- If beginners look confused: "Think of it like marking 'no answer' on a survey — that is an answer in itself."

---

## Slide 41: Feature Transformation: Kailash Bridge

**Time**: ~1.5 min
**Talking points**:

- "FeatureEngineer creates new columns. PreprocessingPipeline scales and encodes. Split the data first: setup() learns from every row you give it, so give it the training rows only, then call transform() on the test rows. Frequency, WoE and cyclical encoding are not built in: write them in Polars."
- Bridge slide — connect theory to engine.

**[PAUSE FOR QUESTIONS — 2 min]**

**Transition**: "We have many features now. Which ones do we keep?"

---

## Slide 42: C. Feature Selection

**Time**: ~1.5 min
**Talking points**:

- "We generated many features in Section B. Now we need to prune. More features is not always better — the curse of dimensionality means more features can actually hurt performance."
- Section header.

---

## Slide 43: Filter: Variance Threshold

**Time**: ~30 sec
**Talking points**:

- "This is the simplest feature selection method. If a column barely changes, it cannot help distinguish between outcomes. Drop it."
- Quick slide.

---

## Slide 44: Filter: Correlation Threshold

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Correlation is fast and intuitive, but it only catches linear relationships. Always pair with mutual information for a more complete picture."

---

## Slide 45: Filter: Mutual Information

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Mutual information is strictly more powerful than correlation — it captures any relationship, not just linear ones. The cost is slightly more computation and the need for binning or KDE for continuous variables."
- If experts look bored: "MI estimation for continuous variables uses k-nearest neighbours (Kraskov estimator). The bin-based estimator is biased upward with few rows per bin."
- "Why not just use correlation? Correlation only captures linear relationships. A feature with zero correlation can have high mutual information."
- Walk through the formula. "If X and Y are independent, MI = 0. Higher MI = more useful feature."

---

## Slide 46: Filter: Chi-Squared and ANOVA F-Test

**Time**: ~1 min (THEORY)
**Talking points**:

- "These are classical statistical tests repurposed for feature selection. They are fast and well-understood. The p-value tells you if the association is statistically significant."
- If experts look bored: "Note that chi-squared requires non-negative features and assumes no ordering."

---

## Slide 47: Wrapper: Forward, Backward, and RFE

**Time**: ~1 min (THEORY)
**Talking points**:

- "Wrappers are the most accurate selection method because they evaluate features in the context of the actual model. The price is computational cost."
- If experts look bored: "Sequential Feature Selector with cross-validation is the production-grade version — it prevents overfitting the feature selection to a single train/test split."

---

## Slide 48: Embedded: L1 (Lasso) Regularisation

**Time**: ~2 min (THEORY)
**Talking points**:

- "Lasso is the only linear model that does feature selection and prediction simultaneously. The lambda parameter controls how aggressively features are eliminated."
- Draw the diamond vs circle geometry on the board.
- "Imagine a ball rolling downhill (loss function) hitting a diamond-shaped wall (constraint). It hits a corner — that corner means some coefficients are zero."

---

## Slide 49: Embedded: Tree-Based Feature Importance

**Time**: ~2 min (THEORY)
**Talking points**:

- "Tree-based importance is the most commonly used feature selection method in practice because tree models (Random Forest, XGBoost) are the most commonly used models for tabular data."
- If experts look bored: "Gini importance is biased toward features with more categories or more unique values — this is a well-documented problem (Strobl et al., 2007)."

---

## Slide 50: Boruta Algorithm

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Boruta answers a different question than most methods. Instead of 'rank features by importance,' it asks 'is this feature more important than random?' That is a much more useful question."
- If experts look bored: "The binomial test gives a p-value for each feature. The default uses Bonferroni correction for multiple testing."
- "By comparing against the best random noise, Boruta finds ALL relevant features, not just the top-k."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 51: Stability Selection

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Stability selection adds a layer of statistical rigour on top of any selection method. If a feature is only important on one particular subset of your data, you should not trust it."
- If experts look bored: "The key insight is that subsampling + thresholding gives error control even when the base method (Lasso) has none."
- "Run feature selection on many subsamples. Features consistently selected are truly important."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 52: SHAP-Based Feature Selection

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "SHAP is the gold standard for feature importance in 2026. It is the only method that satisfies all four Shapley axioms — efficiency, symmetry, dummy, and linearity."
- Preview of M3 content.

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 53: Multicollinearity: VIF

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "VIF is essential for linear models. Tree models are immune to multicollinearity but still benefit from removing redundant features for speed and interpretability."
- Walk through: "If floor_area and num_rooms have VIF > 10, they share so much information that keeping both confuses the linear model."

---

## Slide 54: The Curse of Dimensionality

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "This is the fundamental reason feature selection matters. More features is not always better. At some point, you are just adding noise dimensions that drown out the signal."
- If beginners look confused: "Imagine trying to find a needle in a room. Now imagine the room is the size of a football field. Now imagine it is the size of the universe. That is what happens in high dimensions."

---

## Slide 55: Feature Selection Decision Guide

**Time**: ~1 min
**Talking points**:

- "Another cheat sheet to photograph. In practice, use a pipeline: variance threshold first, then mutual information or correlation filter, then permutation importance or Boruta for final selection."

---

## Slide 56: Feature Selection: Kailash Bridge

**Time**: ~30 sec
**Talking points**:

- "One call to select() uses one method and gives you a ranked list: which features were kept and which were dropped. Call it twice to compare two methods. Variance thresholds, VIF and Boruta are not built in: use Polars or scikit-learn for them."
- Bridge slide.
  **Transition**: "Selection keeps columns. Extraction makes new ones."

---

## Slide 57: D. Feature Extraction

**Time**: ~30 sec
**Talking points**:

- Section header.
- "Selection chooses from what you have. Extraction creates something new."

---

## Slide 58: PCA as Feature Extraction (Preview)

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "PCA is a preview of Module 4. We mention it here because it is the most common feature extraction method. Full derivation — eigendecomposition, scree plots, variance explained — comes in the unsupervised ML module."

---

## Slide 59: Domain-Specific Feature Extraction

**Time**: ~1 min
**Talking points**:

- "RFM features are the canonical example of domain-specific extraction. Three simple features — recency, frequency, monetary — capture most of the signal in customer behaviour data. These are features that a model COULD learn but would need 10x more data to discover."

---

## Slide 60: Polynomial Features

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Polynomial features are how linear models capture non-linear relationships. By adding x-squared and x1\*x2, a linear model can learn curves and interactions."
- If experts look bored: "Polynomial features are the basis of kernel trick intuition — the kernel maps data to this higher-dimensional space implicitly."
- "Be careful: feature explosion is real. p features with degree d creates many columns."

---

## Slide 61: Feature Extraction vs Selection vs Engineering

**Time**: ~30 sec
**Talking points**:

- "These three approaches complement each other. In a production pipeline, you typically do all three, in this order."
  **Transition**: "Now the mistake from the opening case, in detail."

---

## Slide 62: E. Data Leakage

**Time**: ~30 sec
**Talking points**:

- Section header — connect back to the opening case.
- "Remember the invented story of the clinical trial? That was data leakage. We are now going to formalize exactly what leakage is, how it happens, and how to prevent it."

---

## Slide 63: What Is Data Leakage?

**Time**: ~1.5 min
**Talking points**:

- "Leakage is invisible in your metrics. The model looks great on evaluation data. It only fails in production where the leaked information is not available."
- If beginners look confused: "Imagine studying for a test with the answer key. You score 100%. Does that mean you learned the material? No."

---

## Slide 64: Target Leakage: Examples

**Time**: ~1.5 min
**Talking points**:

- "For each example, ask yourself: would this information be available when I need to make the prediction? If the answer is no, it is leakage."
- Go through each row.

---

## Slide 65: Temporal Leakage: Point-in-Time Correctness

**Time**: ~2 min (THEORY)
**Talking points**:

- "This is the most important concept in this entire module. Draw a timeline on the board. Everything to the left of 'prediction made' is fair game. Everything to the right is leakage."
- If experts look bored: "FeatureStore returns only rows stamped on or before the as_of date you pass. It cannot see that a stored value was computed from later data. You must check that."
- Common leakage sources: rolling mean includes future data, target encoding uses all data, feature computed after the event, join brings future records.
- Detection: suspiciously high accuracy, performance drops in production, one feature dominates importance.
- If beginners look confused: "The rule is simple: at the moment you need the prediction, would this information actually exist? If not, you cannot use it."

---

## Slide 66: Train-Test Contamination

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "This is the most common form of leakage and the easiest to make. The rule is simple: SPLIT FIRST, then preprocess."
- Show both code blocks side by side.

---

## Slide 67: Detecting Leakage

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Adversarial validation is a clever technique: you label train data as 0 and test data as 1, then train a classifier. If it can distinguish them, your train and test are drawn from different distributions — often because of drift, or a column such as a date or an ID."

---

## Slide 68: Prevention: The Feature Pipeline

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Manual discipline fails — someone forgets, someone is tired, someone does not know. FeatureStore makes the date filter one argument, as_of, instead of a join that everyone writes again. Without as_of it returns the latest values, so always pass it for training data."

---

## Slide 69: Opening Case Revisited

**Time**: ~1.5 min
**Talking points**:

- "Full circle back to the opening case, our invented story. The team was brilliant — their model was state of the art. But one leaked feature destroyed $2.1 billion in value."
- Let this sink in.

**[PAUSE FOR QUESTIONS — 3 min]**

**Transition**: "Next: values that are not there at all."

---

## Slide 70: F. Missing Data

**Time**: ~30 sec
**Talking points**:

- Section header.
- "Missing data is everywhere in real-world datasets. How you handle it can dramatically affect your model's performance and fairness."

---

## Slide 71: Why Is Data Missing? Three Mechanisms

**Time**: ~2 min (THEORY)
**Talking points**:

- "The mechanism determines the correct response. MCAR is rare in practice — most real-world missing data is MAR or MNAR."
- If experts look bored: "Little's MCAR test: a chi-squared test on the pattern of missingness. If it rejects, data is not MCAR."

---

## Slide 72: Simple Imputation Methods

**Time**: ~1.5 min
**Talking points**:

- "Mean/median imputation is the most common approach. It is fast and easy. But it underestimates variance — all imputed values are identical, which makes the feature look more concentrated than it really is."

---

## Slide 73: Advanced Imputation: KNN and MICE

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "MICE is the most principled imputation method. It creates multiple imputed datasets and combines them using Rubin's rules — this properly accounts for the uncertainty introduced by imputation."
- If experts look bored: "MissForest uses random forests as the conditional model in MICE, which handles non-linear relationships."

---

## Slide 74: Multiple Imputation: Rubin's Rules

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "The beauty of Rubin's rules is that they properly account for the fact that imputed values are uncertain. Single imputation pretends the imputed values are real. Multiple imputation says 'I am not sure what the missing value was — here are my best guesses, and here is how uncertain I am.'"
- If experts look bored: "M=5 is sufficient for point estimates. M=20+ is needed for confidence interval coverage."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 75: When to Drop vs Impute

**Time**: ~1 min
**Talking points**:

- "There is no universal answer. The right approach depends on how much is missing, why it is missing, and what your model needs."

---

## Slide 76: Missing Data: Kailash Bridge

**Time**: ~30 sec
**Talking points**:

- "PreprocessingPipeline fills missing values in the same call that scales and encodes. The key is setup() on training data, then transform() on test data with the same stored values. It does not add missing indicators, so we add that column in Polars first."
- Bridge slide.
  **Transition**: "The features are ready. To know whether they help, you need experiments."

---

## Slide 77: G. Experiment Design

**Time**: ~30 sec
**Talking points**:

- "We now shift gears from feature engineering to experiment design. These are complementary skills: features help your model learn, experiments prove your model works."
- Section header.

---

## Slide 78: Causation vs Correlation

**Time**: ~1.5 min
**Talking points**:

- "This is perhaps the most important distinction in all of data science. Billions of dollars are wasted every year because teams confuse correlation with causation."
- Use the ice cream example — it is memorable.
- "ML models learn correlations. They cannot, by themselves, tell you what causes what. That is why causal inference in Section H matters."
- If beginners look confused: "Just because two things happen together does not mean one causes the other."

---

## Slide 79: The Randomized Controlled Trial (RCT)

**Time**: ~1.5 min
**Talking points**:

- "RCTs are the gold standard in medicine (drug trials), tech (A/B tests), and social science. The key insight is that randomisation makes the groups comparable on ALL variables — even ones you did not measure."
- Five key ingredients: hypothesis, control, treatment, random assignment, metric.
- If beginners look confused: "Think of cooking: you make two batches of the same recipe, changing only one ingredient. Then you taste both. That is an experiment."

---

## Slide 80: A/B Testing: The Tech Industry RCT

**Time**: ~1.5 min
**Talking points**:

- "A/B testing is the most common form of experimentation in tech. Every major tech company runs thousands of A/B tests simultaneously. Google alone runs over 10,000 experiments per year."
- "After enough people have seen each version, you use statistics to determine whether the difference is real or just random noise."
- If beginners look confused: "It is like a taste test. Half the people get recipe A, half get recipe B, you count which gets more thumbs up."

---

## Slide 81: Sample Size Calculation

**Time**: ~2 min (THEORY)
**Talking points**:

- "Always calculate sample size BEFORE running the experiment. Running until you see significance is called p-hacking — and it inflates your false positive rate far above 5%."
- Walk through the formula with real numbers.
- "Power analysis is how you avoid wasting time on an experiment that was never going to detect anything."

---

## Slide 82: Minimum Detectable Effect (MDE)

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "'No significant effect' and 'no effect' are completely different statements. If your MDE is 5% but the true effect is 2%, a non-significant result is expected — not evidence of no effect."

---

## Slide 83: Randomisation Strategies

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "Simple randomisation is fine for large experiments (10,000+ users). For smaller experiments, stratified randomisation ensures balance on important variables."

---

## Slide 84: Multiple Treatment Arms and Factorial Designs

**Time**: ~1 min (THEORY)
**Talking points**:

- "Factorial designs are underutilised in industry. A 2x2 factorial gives you the effect of colour, the effect of copy length, AND their interaction — all in one experiment with the same sample size."

---

## Slide 85: Multi-Armed Bandits

**Time**: ~2 min (THEORY)
**Talking points**:

- "Thompson sampling is generally considered the best bandit algorithm as of 2026. It naturally balances exploration and exploitation through Bayesian posterior sampling."
- If experts look bored: "The regret bound for Thompson sampling matches the Lai-Robbins lower bound asymptotically."

---

## Slide 86: Experiment Metrics

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "SRM is the first check before analysing any experiment. If the split ratio is wrong, your randomisation is broken, and no amount of statistical analysis can save the results."
- If experts look bored: "Common SRM causes: bot traffic, caching, redirect issues, session boundary problems."

---

## Slide 87: Common A/B Testing Mistakes

**Time**: ~1.5 min
**Talking points**:

- "Peeking is the number one mistake. If you check your experiment daily and stop when you see p < 0.05, your actual false positive rate can be 30% or higher — not 5%."
- Use this to motivate sequential testing (next section).
- "Testing 20 features at alpha=0.05? You expect 1 false positive by pure chance."
- Bonferroni: conservative, many real effects missed. Benjamini-Hochberg FDR: less conservative, preferred in practice.

---

## Slide 88: Novelty, Primacy, and Network Effects

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Network effects are the biggest challenge in modern A/B testing. If you show a new feature to half your marketplace sellers but they compete with the control sellers, you cannot cleanly separate the effects."
- If experts look bored: "Graph cluster randomisation (GCR) partitions the social graph into clusters and randomises at the cluster level."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 89: Switchback and Geo Experiments

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Switchback and geo experiments are the industry solutions for situations where user-level randomisation is impossible — marketplaces, ride-sharing, content platforms where users interact."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 90: Experiment Design: Kailash Bridge

**Time**: ~1 min
**Talking points**:

- "ExperimentTracker gives you a structured record of every experiment: parameters, metrics, and comparison tools. You choose what to log. It does not run the test or calculate the p-value for you."
- Bridge slide.

**[PAUSE FOR QUESTIONS — 2 min]**

**Transition**: "What if you cannot run an experiment?"

---

## Slide 91: H. Causal Inference

**Time**: ~30 sec
**Talking points**:

- Section header.
- "A/B tests are the gold standard, but you cannot always randomise. You cannot randomly assign people to smoke or not smoke. You cannot randomly assign cities to get a new policy. Causal inference methods let you estimate causal effects from observational data."

---

## Slide 92: Rubin's Potential Outcomes Framework

**Time**: ~2 min (THEORY)
**Talking points**:

- "This is the foundational framework of modern causal inference. The fundamental problem is that we never see the counterfactual — what WOULD have happened if we had done something different."
- If beginners look confused: "Imagine two parallel universes — in one you took the medicine, in the other you didn't. The treatment effect is the difference. But you only live in one universe."
- "ML models predict. Causal inference tells you what would happen if you intervened."
- If beginners look confused: "You cannot give someone a medicine AND not give them the medicine at the same time. One of those outcomes is always imaginary."
- Singapore example: "ATE of cooling measures on all HDB prices. ATT on affected flats. CATE for 3-room vs 5-room."

---

## Slide 93: Propensity Score Methods

**Time**: ~2 min (THEORY)
**Talking points**:

- "Propensity score methods answer: what if treatment and control groups were comparable? By matching on the probability of treatment, we create a pseudo-randomised comparison."
- If experts look bored: "IPW is unbiased if the propensity model is correct. Matching is biased but more robust to misspecification."

---

## Slide 94: Doubly Robust Estimation

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Doubly robust estimation is the state of the art for observational causal inference. It gives you two chances to be right."
- If experts look bored: "The DR estimator also achieves the semiparametric efficiency bound when both models are correct."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 95: Pearl's Causal DAGs

**Time**: ~2 min (THEORY)
**Talking points**:

- "Pearl's framework gives a visual language for causal reasoning. Draw the DAG, identify backdoor paths, condition on the right variables."
- If beginners look confused: "Think of the DAG as a map showing which things cause which other things. The arrows show the direction of causation."
- If experts look bored: "The front-door criterion is useful when you cannot observe the confounder but can observe a mediator."
- d-Separation: "Conditioning on a confounder blocks the backdoor path. Conditioning on a collider opens a spurious path."
- If beginners look confused: "A DAG is a map of what causes what. Drawing it forces you to think about which variables are confounders."

---

## Slide 96: Difference-in-Differences (DiD)

**Time**: ~2 min (THEORY)
**Talking points**:

- "DiD is the workhorse of policy evaluation. Did a new law reduce crime? Compare the treated state with untreated states, before and after the law."
- Draw the classic DiD diagram on the board — two parallel lines, one gets a treatment, measure the gap.
- "The parallel trends assumption is crucial. Always plot pre-treatment data to verify."
- "If both groups were trending similarly before the intervention, the difference in their changes is the causal effect."
- If beginners look confused: "Imagine two towns. Both have rising prices. A new policy affects only one town. Compare how much prices changed in each. The difference is the policy's effect."

---

## Slide 97: DiD: Regression Formulation

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "The regression formulation is more flexible — you can add covariates, fixed effects, and cluster standard errors."
- If experts look bored: "For staggered treatment adoption, use the Callaway-Sant'Anna estimator to avoid negative weighting bias."
- Placebo tests: fake treatment time (should find no effect), fake treatment group (should find no effect), pre-trend regression.

---

## Slide 98: Regression Discontinuity Design (RDD)

**Time**: ~1 min (THEORY)
**Talking points**:

- "RDD exploits an arbitrary threshold. Students with GPA 3.49 and 3.51 are essentially identical — but one gets a scholarship and the other doesn't. That threshold creates a natural experiment."
- If experts look bored: "Bandwidth selection is crucial. Too narrow = high variance. Too wide = bias from non-comparable units."

---

## Slide 99: Instrumental Variables

**Time**: ~1 min (THEORY)
**Talking points**:

- "Finding a valid instrument is the hardest part of IV. The exclusion restriction is untestable — it requires domain knowledge and argumentation."
- If experts look bored: "Weak instruments (F-stat < 10) produce biased estimates. Use Anderson-Rubin confidence intervals for robust inference."

---

## Slide 100: Synthetic Control Method

**Time**: ~1 min (THEORY)
**Talking points**:

- "Synthetic control is brilliant when you cannot randomise and only have one treated unit. You build a counterfactual by combining untreated units."
- If experts look bored: "Recent work combines DiD and synthetic control in a doubly robust framework (Arkhangelsky et al.)."

---

## Slide 101: CUPED: Variance Reduction for Experiments

**Time**: ~2 min (THEORY)
**Talking points**:

- "CUPED is one of the most impactful innovations in A/B testing. By using pre-experiment behaviour as a covariate, it can cut variance by about half — which means you need about half the sample size."
- Walk through the proof: Var(Y - θX) = Var(Y) - 2θ Cov(Y,X) + θ² Var(X). Setting derivative to zero: θ\* = Cov(Y,X) / Var(X).
- If beginners look confused: "If you know how each user behaved BEFORE the experiment, you can subtract out the predictable part, leaving only the treatment effect."
- Singapore example: "Without CUPED: 50,000 users. With CUPED (rho=0.8): 18,000 users. You need 2.8x fewer users."

---

## Slide 102: CUPED: Derivation of Optimal Theta

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "This is one of the cleanest derivations in statistics. The optimal theta is exactly the OLS coefficient. The share of variance that remains is exactly one minus r-squared."
- If experts look bored: "Recent work (2025) combines pre-experiment and in-experiment data for even greater variance reduction."
- "If rho = 0.7, variance drops by 49%. If rho = 0.9, variance drops by 81%."
- If beginners look confused: "The bottom line: the more correlated the pre-experiment behaviour is with the post-experiment metric, the more variance we can remove."

---

## Slide 103: Double/Debiased Machine Learning

**Time**: ~2 min (ADVANCED)
**Talking points**:

- "Double ML allows you to use ANY ML model (random forests, neural nets, boosting) for the nuisance estimation while still getting valid confidence intervals for the causal parameter. This is the bridge between ML and causal inference."
- If experts look bored: "The Neyman orthogonality condition ensures that the estimation error in the nuisance parameters does not contaminate the causal estimate."
- Two models: predict outcome from confounders, predict treatment from confounders. Causal estimate from residual regression.

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 104: Causal Forests for Heterogeneous Effects

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Causal forests are the state of the art for personalised treatment effect estimation. They answer not just 'does it work?' but 'for WHOM does it work?'"
- If experts look bored: "The honesty condition ensures that the trees are not overfitting to the treatment assignment. Use the grf package in R or EconML in Python."
- Singapore application: MRT station openings. Mature estates +S$15K, non-mature +S$42K.
- "Policy insight: target transit investment where it matters most."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 105: Bayesian A/B Testing

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Bayesian A/B testing is gaining rapid adoption because its answers are easy to explain. You can read the posterior at any time, but if you stop as soon as it passes 95%, you still get more false positives. If that rate matters, use the sequential tests on the next slide."
- If experts look bored: "The expected loss criterion — 'choose B if expected loss from choosing B is below threshold' — is often more actionable than the posterior probability."
- Beta-Binomial: add successes to alpha, failures to beta. Use case: conversion rates.
- "Instead of p-values, compute the posterior probability that B beats A."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 106: Sequential Testing: Always-Valid P-Values

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "Sequential testing is the modern solution to the peeking problem. It lets you have your cake and eat it too — continuous monitoring with valid inference."
- If experts look bored: "mSPRT uses a mixture of likelihood ratios over the effect size parameter, producing an anytime-valid p-value."

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 107: Causal Inference Decision Guide

**Time**: ~1 min
**Talking points**:

- "This is your decision tree for causal inference. Start at the top: can you randomise? If yes, run an RCT. If no, work down the list based on your data structure and assumptions."
- Cheat sheet slide.

---

## Slide 108: Causal Inference: Kailash Bridge

**Time**: ~30 sec
**Talking points**:

- "ExperimentTracker logs causal analyses the same way it logs A/B tests. You can compare different causal methods on the same question side by side. The tracker only stores what you log. It does not estimate the effect or test the assumptions."
- Bridge slide.

**[PAUSE FOR QUESTIONS — 3 min]**

**Transition**: "Now let us put features into production."

---

## Slide 109: I. Feature Stores & Engineering at Scale

**Time**: ~30 sec
**Talking points**:

- Section header.
- "We have been engineering features all session. Now: how do you manage them in production? How do you ensure consistency, reuse, and correctness at scale?"

---

## Slide 110: Why Feature Stores?

**Time**: ~1.5 min
**Talking points**:

- "The feature store solves the 'works in training, fails in production' problem. If training and serving use different feature computation logic, your model is serving on data it was never trained on."
- Walk through the problems without one: training-serving skew, no version tracking, no temporal validation, duplicated features.

---

## Slide 111: Feature Store Architecture

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "The dual-store architecture (offline + online) serves two different use cases. Training needs historical data with point-in-time correctness. Serving needs the latest values with low latency."
- This is the general architecture. The Kailash FeatureStore in this course is simpler: one SQL database, no separate online store, and no lineage, freshness or latency monitoring.

---

## Slide 112: Point-in-Time Correctness in Feature Stores

**Time**: ~1.5 min (THEORY)
**Talking points**:

- "This is the feature store's killer feature — pun intended. The store filters by date, so nobody has to write that join by hand. You must still pass as_of: without it, you get the latest values."
- Connect back to Section E on leakage.
- If beginners look confused: "The store always asks: 'what was the most recent value ON OR BEFORE this date?' Never a value stamped later."

---

## Slide 113: Feature Versioning and Lineage

**Time**: ~1 min (THEORY)
**Talking points**:

- "Versioning prevents breaking changes. Lineage enables debugging. Together they give you governance over your feature ecosystem."
- "Lineage = a complete record of where each feature came from, how it was computed, what version is being used."
- Debugging, compliance (MAS, EU AI Act), reproducibility.

---

## Slide 114: Feature Stores: Kailash Bridge

**Time**: ~1.5 min
**Talking points**:

- "Define your schema, register it, store the features, and read them back with as_of. For a new version, register a schema with a new name: the old one stays available. Exercise 8 does exactly this."
- Bridge slide.
  **Transition**: "Let us see the Kailash engines in detail."

---

## Slide 115: J. Kailash Engine Deep Dive

**Time**: ~30 sec
**Talking points**:

- "This section consolidates all the theory-to-engine connections into a comprehensive reference."

---

## Slide 116: FeatureEngineer: Generate + Select

**Time**: ~1 min (THEORY)
**Talking points**:

- "FeatureEngineer is your two-in-one tool: generate features from raw data, then select the best ones. The strategy 'temporal' adds weekday, hour and month for datetime columns. For scaling, encoding and imputation, use PreprocessingPipeline."

---

## Slide 117: FeatureSchema + FeatureField

**Time**: ~1 min (THEORY)
**Talking points**:

- "FeatureSchema is the contract between data producers and data consumers. It declares what a feature should look like, and store.compute() checks columns and missing values against it. store() alone does not check. Types and ranges are not checked in this version."

---

## Slide 118: FeatureStore: Full Lifecycle

**Time**: ~1 min (THEORY)
**Talking points**:

- "This is the full lifecycle. Register once, retrieve many times, register a new schema as definitions evolve. There is no separate online store in this version: serving reads the same database."
- For governance: the schema, its version and the run records can support an audit. Registering a changed schema under the same name is refused, so give a new version a new name.

---

## Slide 119: ExperimentTracker: Full API

**Time**: ~1 min (THEORY)
**Talking points**:

- "ExperimentTracker is your lab notebook for ML. Every run you log is saved and comparable. When someone asks 'why did you choose target encoding over one-hot?', you can show them the experiment comparison."
- "Each run keeps the parameters, metrics and artifacts you log, with timestamps. To reproduce a result you also need the code, the data and the seed."

---

## Slide 120: Theory-to-Engine Mapping: Complete Reference

**Time**: ~1 min
**Talking points**:

- "This is your complete cheat sheet for Module 2. Every row shows: the theory you learned, the engine that implements it, and the specific method call."
- Students should photograph this.

---

## Slide 121: ModelVisualizer: Experiment Insights

**Time**: ~30 sec (THEORY)
**Talking points**:

- "ModelVisualizer grows with you. In M1 it did histograms and scatter plots. Now it does feature importance charts and experiment comparisons."
  **Transition**: "Your turn to think."

---

## Slide 122: K. Discussion Prompts

**Time**: ~4 min
**Talking points**:

- Let students discuss in pairs. These prompts test whether students have internalised the key concepts: leakage detection (Prompt 1), SUTVA violation (Prompt 2), and operational ML (Prompt 3).
- **Feature Leakage in Your Domain**: "Think about your own industry. What data might accidentally leak the future?" Finance: end-of-month balance for mid-month prediction? Healthcare: doctor's notes from the same shift?

---

## Slide 123: Discussion Prompt: Causal Thinking

**Time**: ~4 min
**Talking points**:

- Prompt 4 tests causal thinking (selection bias — healthy people choose to exercise AND have lower costs). Prompt 5 tests method selection (DiD or synthetic control, depending on how many towns were affected).
- **Causal Thinking in Policy**: Walk through Singapore policies — ABSD (DiD), CPF grants (regression discontinuity), MRT stations (DiD + CATE), WFH (Double ML). Discuss challenges for each.
  **Transition**: "Time for the lab."

---

## Slide 124: Lab Setup

**Time**: ~1 min
**Talking points**:

- "Open your exercise files. Each exercise builds on the concepts we covered. Exercises 7 and 8 are especially important — you will build features only from data that existed at the time."
- HDB resale: about 150,000 rows, used in Exercises 1, 6 and 8. Exercise 7 uses hospital data. All of it is synthetic.
- A/B test data from an online shop, with a pre-experiment covariate for CUPED, and cooling measure dates for DiD.
- "All imports, data loading, and structure are given. You fill in engine parameters, some method calls, interpretation of results."
- "Start with ex_1 and work through. Solutions are available if you get stuck."

**[SWITCH TO EXERCISE DEMO]**

- Open ex_1.py. Walk through the structure.

**Transition**: "Let us collect what we learned."

---

## Slide 125: Synthesis: What Everyone Should Remember

**Time**: ~1.5 min
**Talking points**:

- "These six points are the foundation. If you remember nothing else from today, remember these."

---

## Slide 126: Synthesis: If You Followed the Maths

**Time**: ~1 min (THEORY)
**Talking points**:

- "If you followed the mathematical derivations, these are the key results. You will use several of them in the exercises, written out in Python."

---

## Slide 127: Synthesis: For the Experts

**Time**: ~1 min (ADVANCED)
**Talking points**:

- "These are the cutting-edge insights. If you want to go deeper, the references are in the course materials."
- Point to key references: Deng et al. for CUPED, Chernozhukov for Double ML, Athey & Imbens for causal forests, Pearl for DAGs.

**[CAN SKIP IF RUNNING SHORT]**

---

## Slide 128: Kailash Cumulative Map — After Module 2

**Time**: ~30 sec
**Talking points**:

- "Seven engines now. Four new this module. By the end of the programme, you will have used all 13 Kailash ML engines."
- "Next module adds: TrainingPipeline, HyperparameterSearch, ModelRegistry, WorkflowBuilder."

---

## Slide 129: Preview: Module 3 — Supervised ML

**Time**: ~30 sec
**Talking points**:

- "Module 3 builds directly on Module 2. The features you engineer become inputs to TrainingPipeline. The experiments you design validate whether the model actually works."
- Preview to create anticipation.
- "Module 3 takes the features from your store and turns them into production models."

---

## Slide 130: Assessment Preview

**Time**: ~30 sec
**Talking points**:

- "The assessment tests practical application, not memorisation. You need to run the code, generate outputs, and interpret them in context."
- "AI-resilient: questions require running code and interpreting YOUR specific outputs."
  **Transition**: "One last look at where we started."

---

## Slide 131: Module 2 Complete

**Time**: ~30 sec
**Talking points**:

- Close with the provocation.
- "Remember the story of the clinical trial. Point-in-time correctness is not a nice-to-have — it is the difference between a model that works and a model that destroys value. See you in Module 3."
- "You now reason about data — features, experiments, causation."

---

## Time Budget

| Section                           | Slides                | Time         |
| --------------------------------- | --------------------- | ------------ |
| Opening, roadmap and depth layers | 1-6                   | ~4 min       |
| Opening case (invented story)     | 7-9                   | ~5 min       |
| A. What is a feature?             | 10-19                 | ~13.5 min    |
| B. Feature transformation         | 20-41                 | ~30.5 min    |
| C. Feature selection              | 42-56                 | ~18.5 min    |
| D. Feature extraction             | 57-61                 | ~5 min       |
| E. Data leakage                   | 62-69                 | ~11.5 min    |
| F. Missing data                   | 70-76                 | ~8 min       |
| G. Experiment design              | 77-90                 | ~19 min      |
| H. Causal inference               | 91-108                | ~24 min      |
| I. Feature stores                 | 109-114               | ~7.5 min     |
| J. Kailash engine deep dive       | 115-121               | ~6 min       |
| K. Discussion prompts             | 122-123               | ~8 min       |
| Lab setup, synthesis and closing  | 124-131               | ~6.5 min     |
| Pauses for questions              | after 41, 69, 90, 108 | ~10 min      |
| **Total**                         |                       | **~177 min** |

**If you run short**: skip the 15 ADVANCED slides (31, 33, 37, 50, 51, 52, 74, 88, 89, 94, 103, 104, 105, 106, 127). This saves ~16 min.

**If you have time for live coding** (3 to 5 min each):

- After slide 41: define a schema, generate features.
- After slide 90: create an experiment, log parameters and metrics.
- After slide 114: define a schema, store the features, retrieve them with as_of.

**Best break point**: after slide 69 (~93 minutes in), at the end of the leakage section.
