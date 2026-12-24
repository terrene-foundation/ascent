# Module 4: Unsupervised ML, Anomaly Detection & NLP -- Speaker Notes

Total time: ~180 minutes (3 hours of lecture, without breaks)

The deck has one section for each lesson, 4.1 to 4.8, in the order of the exercises.
Numbers marked as an example on a slide are made up for teaching. All lab data is synthetic.

---

## Slide 1: Module 4

**Time**: ~1 min
**Talking points**:

- Read the question aloud and pause. The opening case shows where the 10,000 comes from.
- Modules 1 to 3 always had an answer to check against. Today most of the data has none.
- The coloured label on each slide tells you its level: green for everyone, blue for the maths, purple for experts.
- If beginners look confused: "By the end of today you will know what to do when nobody gives you the right answer."
- If experts look bored: "We derive EM for Gaussian mixtures and open up HDBSCAN, t-SNE and BERTopic."
  **Transition**: "First, a quick look at where you have been."

---

## Slide 2: Recap: Your Journey So Far

**Time**: ~1 min
**Talking points**:

- Recap only. Do not teach these topics again.
- The thread so far: explore the data, build features, predict a known answer.
- Module 3 needed labels for everything. Most data in the world has none.
- If beginners look confused: "A label is an answer key. Today you mostly work without one."
- If experts look bored: "Which of your Module 3 metrics still make sense without labels? None of them."
  **Transition**: "So what is new today?"

---

## Slide 3: What Is New in Module 4

**Time**: ~1 min
**Talking points**:

- Left side: no labels, so no single right answer. This is harder to judge than Module 3.
- Right side: what happens after a model is trained.
- Students should note the six new tools.
- If beginners look confused: "We take each piece slowly, with an example first."
- If experts look bored: "Watch how 4.5 reuses three earlier lessons in one pipeline."
  **Transition**: "Here is the same plan as eight questions."

---

## Slide 4: Module 4 Roadmap

**Time**: ~1 min
**Talking points**:

- One lesson, one exercise, one question.
- Say clearly that the data is synthetic. Results show how the methods behave, not facts about Singapore.
- Suggest a break after 4.3.
  **Transition**: "Where do the new tools fit with the ones you know?"

---

## Slide 5: Cumulative Kailash Engine Map

**Time**: ~1 min
**Talking points**:

- Point to the Module 4 box. Everything to its left is already in the students' hands.
- Module 5 builds AI agents, which can call models like the one you serve in 4.8.
  **Transition**: "Now, why do we need all this? One real dataset shows it."

---

## Slide 6: Opening Case: 99.8% Accurate, Catches Nothing

**Time**: ~2 min
**Talking points**:

- Ask first: "Who would approve a model that is 99.8% accurate?" Then reveal what the model does.
- 492 out of 284,807 is 0.17%. When the thing you look for is this rare, accuracy says almost nothing.
- Exercise 4 uses a synthetic table with the same shape: 28 anonymous columns, an amount and a time.
- If beginners look confused: "A smoke alarm with no battery is also right on almost every day of the year."
- If experts look bored: "What is the average precision of the constant model? The fraud rate, 0.0017."
  **Transition**: "The opposite mistake is just as common: too many alarms."

---

## Slide 7: The Alarm Problem

**Time**: ~2 min
**Talking points**:

- These numbers are an example, chosen for easy arithmetic. Work through them on the board.
- A 0.1% error rate sounds tiny. Multiplied by 10 million it is a full-time job for a large team.
- This is where the 10,000 on the title slide comes from.
- If beginners look confused: "Imagine a fire alarm that rings 10,000 times a day. Would you still run?"
- If experts look bored: "Precision here is at most 1%. The base rate decides precision more than the false positive rate does."
  **Transition**: "Fraud data has a second problem: often there are no labels at all."

---

## Slide 8: Why This Matters for Module 4

**Time**: ~1.5 min
**Talking points**:

- Each line is one real difficulty and the lesson that deals with it.
- Return to this table at the end of the day and ask which lines the class can now handle.
- If beginners look confused: "Each lesson solves one piece of the same puzzle."
- If experts look bored: "Think about how you would combine these into one monitoring system."
  **Transition**: "Before we start: what exactly changes when the labels go away?"

---

## Slide 9: Supervised vs Unsupervised: The Key Shift

**Time**: ~2 min
**Talking points**:

- Go through the table row by row. The third row matters most.
- An unsupervised method cannot tell you that it found nothing. It will always return something.
- X means the input columns, y means the column to predict.
- If beginners look confused: "Supervised: the teacher marks your work. Unsupervised: you sort the photos, and only a family member can say if the piles make sense."
- If experts look bored: "How would you test whether structure is real? We return to that at the end of 4.1."
  **Transition**: "Unsupervised methods also do something useful for Module 3 models: they make features."

---

## Slide 10: The Feature Engineering Spectrum

**Time**: ~1 min
**Talking points**:

- In Module 2 you decided which features to make. Today an algorithm finds them in the data.
- In 4.7, and in depth in Module 7, a neural network learns features while it learns the task.
- Keep this picture in mind: every method today turns rows into one or more new columns.
- If beginners look confused: "A feature is a column that a model can use."
- If experts look bored: "The unsupervised features ignore y. That is their strength with few labels and their weakness for a specific task."
  **Transition**: "We begin with the simplest question: which rows are alike?"

---

## Slide 11: 4.1 Clustering

**Time**: ~0.5 min
**Talking points**:

- The first unsupervised method. We compare four ways of forming groups, then judge them.
  **Transition**: "What does it mean to group things without being told the groups?"

---

## Slide 12: What Is Clustering?

**Time**: ~1 min
**Talking points**:

- The dots are customers. Dots that are close together have similar numbers in their columns.
- The algorithm returns group numbers. A person has to look at each group and give it a name.
- If beginners look confused: "Sort a box of buttons without being told how. You would still make sensible piles."
- If experts look bored: "Everything depends on how you measure 'similar'. That choice is yours, not the algorithm's."
  **Transition**: "Close together: measured how? This is where most beginners go wrong."

---

## Slide 13: Scale First: Distance Has Units

**Time**: ~1.5 min
**Talking points**:

- Distance here means Euclidean distance: the straight line you would measure with a ruler.
- Without scaling, the clusters of flats are really just bands of rent.
- StandardScaler subtracts the mean of a column and divides by its standard deviation.
- Exercise 1 does this first, before any clustering.
- If beginners look confused: "If one column is in metres and another in millimetres, the millimetre numbers shout louder."
- If experts look bored: "Scaling is a modelling choice: it says that one standard deviation matters equally in every column."
  **Transition**: "Now the simplest clustering algorithm."

---

## Slide 14: K-Means: The Simplest Clustering Algorithm

**Time**: ~2 min
**Talking points**:

- Walk through the four steps with six points drawn on the board and k = 2.
- Only two actions repeat: join the nearest centre, then move the centre.
- k is chosen by you, before the algorithm starts.
- If beginners look confused: "Three magnets on a table of iron filings. Each filing goes to the nearest magnet, then each magnet moves to the middle of its filings."
- If experts look bored: "The mean is the point with the smallest sum of squared distances. That is why the update step uses a mean."
  **Transition**: "What is this procedure actually minimising?"

---

## Slide 15: Lloyd's Algorithm: K-Means Formally

**Time**: ~1.5 min (THEORY)
**Talking points**:

- J adds up the squared distance from every point to its own centroid. Small J means tight groups.
- The two boxes are the two steps you just saw. Neither step can make J larger.
- In the lab you read J as km.inertia_.
- If beginners look confused: "J measures how untidy the groups are."
- If experts look bored: "Keep the pattern in mind: assign, then update. Lesson 4.2 replaces the hard assignment with a probability."
  **Transition**: "If J never goes up, do we always reach the best answer?"

---

## Slide 16: Convergence and K-Means++

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Converges means: stops changing. It does not mean: found the best answer.
- K-means++ makes far-away points more likely to be chosen, so the starting centres spread out.
- n_init repeats the run. random_state makes your result repeatable.
- If beginners look confused: "If you start in the wrong valley, walking downhill leads you to the wrong lowest point. So start several times."
- If experts look bored: "Arthur and Vassilvitskii (2007) prove an expected cost within O(log k) of the optimum from the seeding alone."
  **Transition**: "We still have to choose k."

---

## Slide 17: Choosing k: The Elbow Method

**Time**: ~1 min (THEORY)
**Talking points**:

- J can never choose k by itself: with one cluster per point it is zero.
- The bend shows where extra clusters stop paying off. Often there is no clear bend.
- If beginners look confused: "Buying a second umbrella helps a little. A tenth does not."
- If experts look bored: "For uniform data J also falls smoothly. Comparing with that fall is the idea of the gap statistic."
  **Transition**: "Here is a score that does have a best value."

---

## Slide 18: Choosing k: The Silhouette Score

**Time**: ~2 min (THEORY)
**Talking points**:

- Work out the first row: 6 minus 2 is 4, divided by the larger number, 6, gives 0.67.
- Near 1 is good, near 0 is on the border, below 0 means the point sits closer to another group.
- The score compares rows with each other, so the work grows with the square of the number of rows.
- If beginners look confused: "Are you closer to your own team or to the next team?"
- If experts look bored: "Silhouette rewards round, separated groups. It can prefer a wrong k-means split over the true crescents."
  **Transition**: "A different question: is this better than no structure at all?"

---

## Slide 19: Choosing k: The Gap Statistic

**Time**: ~1 min (THEORY)
**Talking points**:

- Tibshirani, Walther and Hastie, 2001.
- E star means: make many random datasets, cluster each, and average the result.
- The exercise uses the silhouette score. The gap statistic is the tool to remember when you doubt that any groups exist.
- If beginners look confused: "Is my pattern stronger than the pattern I would see in random dots?"
- If experts look bored: "The choice of the random reference matters. The paper also proposes a box aligned with the principal components."
  **Transition**: "The lab table has two more columns of scores."

---

## Slide 20: Two More Scores: CH and DB

**Time**: ~1 min (THEORY)
**Talking points**:

- Read the middle column aloud. The formulas are for reference.
- Watch the direction: for Davies-Bouldin, low is good.
- CH has no fixed range, so compare it only between results on the same data.
- If beginners look confused: "Three judges, three opinions. You still have to know what the groups are for."
- If experts look bored: "All three favour round clusters. None of them is fair to density-based methods."
  **Transition**: "And round clusters are exactly what real data does not always give us."

---

## Slide 21: When K-Means Fails

**Time**: ~1 min
**Talking points**:

- The points are simulated. Both pictures show the same points. Only the colours differ.
- On the left, k-means draws a straight border between two centres and cuts both crescents.
- An outlier pulls the average towards itself, so one strange row can move a whole centroid.
- If beginners look confused: "K-means can only cut with straight lines."
- If experts look bored: "The borders between centroids are the edges of a Voronoi diagram, so every k-means cluster is convex."
  **Transition**: "Spectral clustering looks at connections instead of centres."

---

## Slide 22: Spectral Clustering: Follow the Connections

**Time**: ~1 min (THEORY)
**Talking points**:

- You can walk along a crescent from neighbour to neighbour. That is why both ends belong together.
- An eigenvector is a special direction of a matrix. Here it gives each point a new coordinate.
- Exercise 1 uses affinity="rbf": the link strength fades smoothly with distance.
- If beginners look confused: "Cut the friendship network where the fewest friendships break."
- If experts look bored: "In practice the normalised Laplacian is used. It comes from a relaxation of the normalised cut problem of Shi and Malik (2000)."
  **Transition**: "The same matrix can also hint at how many groups there are."

---

## Slide 23: The Eigengap: A Hint for k

**Time**: ~1 min (ADVANCED)
**Talking points**:

- The example eigenvalues are made up to show the rule.
- Cut(A,B) is the strength of the links that you break. Vol(A) is the total link strength of the points in A.
- This slide can be skipped.
- If experts look bored: "Finding the best normalised cut is NP-hard. Spectral clustering solves a relaxed version exactly, then rounds with k-means."
  **Transition**: "The next idea needs no k at all."

---

## Slide 24: Density: Clusters Are Crowded Places

**Time**: ~1.5 min
**Talking points**:

- DBSCAN joins core points that are within epsilon of each other into one cluster.
- You do not choose the number of clusters, and the shape can be anything.
- Its real problem is the picture: two clusters with different density need two different values of epsilon.
- If beginners look confused: "A city is where many people live close together. The space between cities is mostly empty."
- If experts look bored: "Core points form connected components of the epsilon-graph. Border points can depend on the order of processing."
  **Transition**: "HDBSCAN removes epsilon."

---

## Slide 25: HDBSCAN: Try Every Density

**Time**: ~1.5 min
**Talking points**:

- The H stands for hierarchical: it builds the whole family tree of clusters, from dense to sparse.
- You no longer choose k or epsilon. You say how small a cluster may be.
- Different densities are fine, because each cluster is chosen at its own sea level.
- If beginners look confused: "Do not ask how many islands there are at one tide. Ask which islands you see at most tides."
- If experts look bored: "Campello, Moulavi and Sander (2013). In scikit-learn, min_samples counts the point itself."
  **Transition**: "How does it do this without running DBSCAN a million times?"

---

## Slide 26: HDBSCAN: The Algorithm

**Time**: ~1 min (THEORY)
**Talking points**:

- Steps 1 and 2 stretch the map so that sparse points move away from the dense groups.
- Steps 3 and 4 build the family tree with one pass instead of many DBSCAN runs.
- Step 5 is the island picture: a cluster that survives many sea levels has high stability.
- If beginners look confused: "Remember the islands. This slide is how the computer finds them."
- If experts look bored: "Choosing clusters by total stability is called excess of mass, 'eom' in the settings. 'leaf' gives many small clusters instead."
  **Transition**: "HDBSCAN refuses to place some customers. Is that good or bad?"

---

## Slide 27: Noise Is an Answer Too

**Time**: ~1.5 min
**Talking points**:

- The numbers are an example, not the lab result. Students compare with their own table.
- The score alone would pick HDBSCAN. Then 11% of the customers would have no contact person.
- If a method finds fewer than two clusters, the silhouette score cannot be computed. The lab code skips it.
- If beginners look confused: "If a teacher marks only the easy questions, the class average goes up."
- If experts look bored: "Report coverage together with the score, as you would with a classifier that may abstain."
  **Transition**: "You have groups. What do they mean?"

---

## Slide 28: From Numbers to Names: Cluster Profiles

**Time**: ~1 min
**Talking points**:

- The numbers are an example. The lab prints the same kind of table for the method it chooses.
- The marks show differences of more than 10%.
- The name is a judgement. Two people may choose different names, and someone who knows the customers should check it.
- If beginners look confused: "The computer makes the piles. You write the labels on the boxes."
- If experts look bored: "Profiling on the clustering columns is circular: they differ by construction. Check columns that you left out, such as churn."
  **Transition**: "The engine does the repetitive part."

---

## Slide 29: Kailash Bridge: ClusteringEngine

**Time**: ~1.5 min
**Talking points**:

- In Exercise 1 you first write the loop over k yourself. Then you replace it with this one call.
- The engine scores every row it gets, without sampling, so give it 10,000 rows and not 100,000.
- AutoMLEngine does not help here. It needs a column to predict.
- If beginners look confused: "It is your loop from Task 1, already written."
- If experts look bored: "The engine's spectral option links nearest neighbours, while the exercise uses affinity='rbf', so the results differ."
  **Transition**: "One question remains: are the groups real?"

---

## Slide 30: Are the Clusters Real?

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Cluster 2 in one run may be cluster 0 in the next. ARI compares pairs of rows, so the numbers do not matter.
- Stability is necessary but not sufficient. You still need someone who knows the field.
- This slide can be skipped.
- If experts look bored: "Prediction strength (Tibshirani and Walther, 2005) is a close relative: cluster one half and predict the other."
  **Transition**: "So far each customer gets one group. What if a customer fits two?"

---

## Slide 31: 4.2 EM & Gaussian Mixture Models

**Time**: ~0.5 min
**Talking points**:

- K-means says "group 3". A mixture model says "55% group 3, 35% group 1, 10% group 2".
- EM stands for expectation-maximisation, the two steps that fit the model.
  **Transition**: "Start with the difference between the two kinds of answer."

---

## Slide 32: Hard vs Soft Clustering

**Time**: ~1 min
**Talking points**:

- Hard means one label. Soft means one probability per group, and the probabilities add up to 1.
- The bell curve is the normal distribution from Module 2.
- If you need one label in the end, take the group with the largest probability.
- If beginners look confused: "Are you 100% one type of shopper? Probably not."
- If experts look bored: "Soft assignments are k numeric features for a later model, where a hard label is only one category."
  **Transition**: "What does such a model assume about the data?"

---

## Slide 33: GMM: The Story Behind the Data

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The formula reads: the chance of seeing x is the sum over all groups of "share of the group" times "how well x fits that group's bell curve".
- The covariance matrix holds the spread in each direction, so a group can be a stretched and tilted ellipse.
- Fitting the model means finding all shares, centres and shapes.
- If beginners look confused: "Several bell curves added together. Each customer came from one of them, but the name tag is lost."
- If experts look bored: "Swapping the component numbers gives the same likelihood, so the labels are arbitrary."
  **Transition**: "In Module 2 you fitted one bell curve by maximum likelihood. Why not simply do that again?"

---

## Slide 34: The Log-Likelihood Problem

**Time**: ~1 min (THEORY)
**Talking points**:

- With a single bell curve the logarithm cancels the exponential, and the best centre is simply the mean.
- Here the logarithm meets a sum and nothing cancels.
- The two boxes are the whole difficulty. The next slide breaks the circle.
- If beginners look confused: "Which came first? It does not matter. Guess one, work out the other, and go round."
- If experts look bored: "With full covariances the likelihood is unbounded: put a component on one point and shrink it. That is why software adds a small constant."
  **Transition**: "Guess, share, refit, repeat."

---

## Slide 35: EM in One Picture

**Time**: ~1 min
**Talking points**:

- Two steps in turn, exactly like k-means, but with shares instead of all or nothing.
- In Exercise 2 you write both steps yourself.
- If beginners look confused: "Each customer splits 100 votes among the groups. Then each group moves towards its voters."
- If experts look bored: "This is coordinate ascent: improve one block of unknowns while the other stays fixed."
  **Transition**: "Now the two steps as formulas. First the E-step."

---

## Slide 36: EM Algorithm: E-Step

**Time**: ~1.5 min (THEORY)
**Talking points**:

- This is Bayes' rule from Module 2: prior times likelihood, divided by the evidence.
- The prior is the size of the group. The likelihood is how well the point fits the curve.
- The result is a table R with one row per point and one column per component. Each row adds up to 1.
- If beginners look confused: "Which curve is higher at this point? That curve gets the bigger share."
- If experts look bored: "In the exercise you test the E-step first with the true parameters, so you know what a good result looks like."
  **Transition**: "With the shares fixed, refit the curves."

---

## Slide 37: EM Algorithm: M-Step

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Read the right-hand column first, then point to the matching formula.
- The order matters: the covariance uses the new mean, not the old one.
- In the exercise the true groups are known, so hard shares should give back nearly the true centres.
- If beginners look confused: "A weighted average, like a course grade in which some tests count more."
- If experts look bored: "Each formula is the weighted maximum likelihood estimate of a Gaussian."
  **Transition**: "Let us do one round by hand."

---

## Slide 38: One Round of EM by Hand

**Time**: ~2 min (THEORY)
**Talking points**:

- Height means the height of the bell curve at that point. The equal weights cancel.
- Point 1: 0.242 divided by 0.242 plus 0.004 is 0.98.
- Then the mean: each point times its share, divided by the total share.
- Let the class work out curve B: its shares are 0.02, 0.12 and 0.50.
- If beginners look confused: "Do only the last row. Equal heights, so half each."
- If experts look bored: "Now predict: what would k-means have done with the point at 2? A tie, broken arbitrarily."
  **Transition**: "By hand this is easy. In a computer there is a trap."

---

## Slide 39: Keeping EM Numerically Safe

**Time**: ~1 min (THEORY)
**Talking points**:

- The smallest ordinary number a computer can store is about 10 to the power minus 308.
- You will see log_probs_max in the E-step code. It is the m on this slide.
- Without the small constant, the likelihood can run off to infinity on one point.
- If beginners look confused: "Logarithms turn tiny numbers into ordinary negative ones."
- If experts look bored: "Neural networks use the same trick inside softmax and cross-entropy."
  **Transition**: "Does this loop always end well?"

---

## Slide 40: EM Convergence

**Time**: ~1 min (THEORY)
**Talking points**:

- "Never goes down" is the most useful debugging tool in this lesson.
- Your own version in Exercise 2 starts from random points. Try another seed and compare the final value.
- The library keeps its final value in lower_bound_, so you can compare several runs.
- If beginners look confused: "Walking uphill in fog. You always go up, but you may end on a small hill."
- If experts look bored: "Convergence is linear and slows down when the components overlap a lot."
  **Transition**: "Why is it guaranteed to go up?"

---

## Slide 41: Why EM Works: The ELBO

**Time**: ~1.5 min (ADVANCED)
**Talking points**:

- Entropy H(q) measures how spread out the guess is.
- KL divergence measures how far apart two distributions are. It is zero only when they are equal. We meet it again with t-SNE.
- Touch, then lift, then touch again: the log-likelihood can only go up.
- If experts look bored: "The M-step need not find the maximum. Any increase will do. That is generalised EM."
  **Transition**: "Next: how free should each curve be?"

---

## Slide 42: Covariance Types: How Free Is the Shape?

**Time**: ~1 min (THEORY)
**Talking points**:

- More freedom fits the data better but needs more rows to estimate.
- With 50 columns, a full covariance has 1,275 numbers for each cluster.
- Both exercises use the full type.
- If beginners look confused: "Full: any stretched balloon. Spherical: only round balloons."
- If experts look bored: "A tied covariance with known labels is the model behind linear discriminant analysis."
  **Transition**: "More components also fit better. So how many should we take?"

---

## Slide 43: Choosing K with BIC and AIC

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The likelihood alone always prefers more components, just as J in k-means always prefers more clusters.
- Exercise 2 prints BIC, AIC, log-likelihood and silhouette for K from 2 to 8.
- If BIC is still falling at the largest K, the data is probably not a neat mix of bell curves.
- If beginners look confused: "A longer explanation must be much better to be worth the extra words."
- If experts look bored: "BIC approximates the marginal likelihood. The regularity conditions fail for mixtures, but it works well in practice."
  **Transition**: "When do you use which method?"

---

## Slide 44: GMM vs K-Means: Summary

**Time**: ~1 min
**Talking points**:

- Use k-means when you want speed and one clear label per customer.
- Use a GMM when groups are stretched or overlap, or when you want to know how sure the assignment is.
- In the lab, the average of the largest share tells you how crisp the groups are. Near 1 is crisp, near 1/K is pure guessing.
- If beginners look confused: "K-means gives a label. A GMM gives a label and how sure it is."
- If experts look bored: "Those probabilities are only as good as the bell curve assumption."
  **Transition**: "And in Kailash?"

---

## Slide 45: Kailash Bridge: GMM in One Call

**Time**: ~1 min
**Talking points**:

- The same call as in 4.1. Only the algorithm name changes.
- sweep_k chooses by silhouette or Calinski-Harabasz. BIC is in the metrics of each result.
- Remember the direction: the best BIC is the smallest.
- If beginners look confused: "Same tool, different method inside."
- If experts look bored: "Extra settings such as covariance_type are passed on to scikit-learn."
  **Transition**: "Our customers have several columns. Can we see them all in one picture?"

---

## Slide 46: 4.3 Dimensionality Reduction

**Time**: ~0.5 min
**Talking points**:

- Three methods: PCA, t-SNE and UMAP. PCA gets the most time, because you compute it yourself in the lab.
  **Transition**: "Why is it a problem to have many columns?"

---

## Slide 47: The Curse of Dimensionality

**Time**: ~1 min
**Talking points**:

- 200 times 199 divided by 2 is 19,900 pairs.
- "Curse of dimensionality" is the name for the trouble that many columns cause.
- We always lose something. The question is how much, and whether it matters.
- If beginners look confused: "Too many columns make everything harder. We want a good summary."
- If experts look bored: "For independent features, the relative contrast between nearest and farthest neighbour goes to zero as the dimension grows."
  **Transition**: "What makes one angle better than another?"

---

## Slide 48: PCA: Finding the Best Shadow

**Time**: ~1.5 min
**Talking points**:

- The points are simulated. PC stands for principal component.
- Ask: "If I may keep only one number per customer, which direction should I measure along?"
- The new axes are at right angles, so the new columns are not correlated with each other.
- If beginners look confused: "Tilt your head until the cloud looks as wide as possible. That is PC1."
- If experts look bored: "Large variance is not always what matters for your task. A low-variance direction can separate the classes."
  **Transition**: "In formulas, four steps."

---

## Slide 49: PCA: The Mathematical Formulation

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Step 1: subtract the mean of each column. Step 2: how do the columns vary together?
- Step 3: an eigenvector is a direction that the matrix only stretches and does not turn. The stretch is the eigenvalue.
- Step 4: measure every row along the best k directions.
- If beginners look confused: "Four steps: centre the data, compare the columns, find the main directions, measure along them."
- If experts look bored: "The eigenvectors are orthogonal because the covariance matrix is symmetric."
  **Transition**: "Why should an eigenvalue be a variance?"

---

## Slide 50: Why the Eigenvalue Is the Variance

**Time**: ~1 min (THEORY)
**Talking points**:

- Without the length condition we could make the variance as large as we like by using a longer v.
- A Lagrange multiplier is the standard way to maximise something under a condition.
- Students who do not know the technique can keep the last line only.
- If beginners look confused: "Take away one sentence: big eigenvalue, important direction."
- If experts look bored: "The k-th component solves the same problem with the extra condition of being orthogonal to the earlier ones."
  **Transition**: "There is a second route, which does not need the covariance matrix."

---

## Slide 51: PCA Through the SVD

**Time**: ~1 min (THEORY)
**Talking points**:

- The link between the two views is one formula: eigenvalue = singular value squared, divided by n minus 1.
- In Exercise 3 you compute PCA with these lines, then compare with scikit-learn.
- full_matrices=False matters: without it, U would be a 100,000 by 100,000 matrix.
- If beginners look confused: "Two routes to the same answer. If both arrive at the same place, you can trust it."
- If experts look bored: "Signs are arbitrary: v and minus v are the same direction. Do not be alarmed if a component flips."
  **Transition**: "How many components should we keep?"

---

## Slide 52: How Many Components? The Scree Plot

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The plot shows an example with seven columns. In the lab you draw your own scree plot with ModelVisualizer.
- Add up the bars until you pass your threshold.
- The three rules may give three answers. Say which rule you used.
- If beginners look confused: "How many ingredients do you need before the soup tastes nearly right?"
- If experts look bored: "Parallel analysis is a better rule than Kaiser: compare with the eigenvalues of shuffled data."
  **Transition**: "What do the components mean?"

---

## Slide 53: Loadings: Reading a Component

**Time**: ~1 min
**Talking points**:

- The numbers are an example. In the lab you print the real loadings from Vt.
- To name a component, look for its largest loadings, then ask what those columns have in common.
- Some books multiply loadings by the square root of the eigenvalue. Then they are correlations.
- If beginners look confused: "It is the list of ingredients with their amounts."
- If experts look bored: "Close eigenvalues make the individual components unstable. Only the plane they span is reliable then."
  **Transition**: "How much did we lose by dropping components?"

---

## Slide 54: Reconstruction: Measuring What You Lost

**Time**: ~1 min (THEORY)
**Talking points**:

- MSE is the mean squared error between the original and the rebuilt table.
- Compress and expand is also how an image file or a sound file is stored.
- X here is already centred. Otherwise add the mean back at the end.
- If beginners look confused: "Fold the map, unfold it, and see how many creases stayed."
- If experts look bored: "A row with a large reconstruction error does not follow the usual pattern. That is a simple anomaly detector."
  **Transition**: "Two rules before you use PCA in earnest."

---

## Slide 55: Two Rules Before PCA

**Time**: ~1 min
**Talking points**:

- Rule 1 is the same rule as for clustering. Rule 2 is the leakage rule from Module 2.
- fit learns, transform applies. Test rows only ever see transform.
- If beginners look confused: "Measure the test students with the ruler you made for the training students. Do not make a new one."
- If experts look bored: "If all columns share one unit, such as pixels, you may prefer to centre without scaling."
  **Transition**: "PCA only draws straight lines. What if the pattern is curved?"

---

## Slide 56: t-SNE: Keep the Neighbours Together

**Time**: ~1.5 min
**Talking points**:

- The name is short for t-distributed stochastic neighbour embedding. Van der Maaten and Hinton, 2008.
- An embedding is a position for each row on the new map.
- The exercise uses 3,000 customers, because t-SNE is slow on many rows.
- If beginners look confused: "Seat the wedding guests so that friends sit together. The distance between two tables means nothing."
- If experts look bored: "Local structure is what matters if you believe the data lies on a low-dimensional manifold."
  **Transition**: "What are these neighbour probabilities?"

---

## Slide 57: t-SNE: The Mathematics

**Time**: ~1 min (THEORY)
**Talking points**:

- p is the neighbour probability with all columns, q is the one on the map. Both add up to 1.
- Sigma i is the width of the bell curve around point i. The perplexity setting decides it.
- Flat paper has less room than 50 dimensions. The heavy tail makes room by letting groups move apart.
- If beginners look confused: "Two lists of who is close to whom. One for the real data, one for the map."
- If experts look bored: "The heavy tail is the difference to the older SNE method, and the reason for the t in the name."
  **Transition**: "How do we make q look like p?"

---

## Slide 58: t-SNE: Objective and Perplexity

**Time**: ~1.5 min (THEORY)
**Talking points**:

- KL divergence is the same measure as in the ELBO slide: how different are two distributions?
- It punishes separating true neighbours much more than placing strangers close together.
- Exercise 3 tries 5, 30 and 50 and prints the KL value for each. Perplexity must be smaller than the number of rows.
- If beginners look confused: "Do you care about your five closest friends or your fifty closest colleagues? You get a different map."
- If experts look bored: "Because P itself changes with perplexity, KL values at different perplexities are not comparable."
  **Transition**: "These maps are beautiful, and easy to misread."

---

## Slide 59: How to Misread a t-SNE Map

**Time**: ~1.5 min
**Talking points**:

- This is the most useful slide of the lesson. Many published plots are misread in exactly these ways.
- The exercise computes a silhouette score on the map. That score describes the map, not the original data.
- If you see groups, go back and check them with the original columns.
- If beginners look confused: "An underground map shows which station comes next. It does not show the real distances."
- If experts look bored: "Clusters can even appear in a map of pure noise at low perplexity."
  **Transition**: "UMAP keeps the idea and removes that last limit."

---

## Slide 60: UMAP: A Map You Can Add To

**Time**: ~1.5 min
**Talking points**:

- UMAP stands for uniform manifold approximation and projection.
- fit and transform are separate. This is what makes UMAP usable in a live system.
- Exercise 3 tries three combinations, from small to wide neighbourhoods. If umap-learn is not installed, the exercise uses PCA instead.
- If beginners look confused: "t-SNE draws a new map each time. UMAP lets you pin new people onto the existing map."
- If experts look bored: "Fixing random_state makes the result repeatable but turns off part of the parallel computing, so it runs slower."
  **Transition**: "What does UMAP optimise?"

---

## Slide 61: UMAP: The Theory in Brief

**Time**: ~1 min (THEORY)
**Talking points**:

- Each point measures distance in units of its own neighbourhood, so dense and sparse areas are treated alike.
- The pull term keeps neighbours close. The push term keeps strangers apart.
- The authors derive this from topology. You do not need that to use it.
- If beginners look confused: "Springs pull friends together, and strangers push each other away."
- If experts look bored: "The random pairs are negative sampling, the same trick you will meet with Word2Vec in 4.5."
  **Transition**: "You will often read that UMAP keeps the global structure better. Does it?"

---

## Slide 62: Does UMAP Really Keep the Big Picture?

**Time**: ~1 min (ADVANCED)
**Talking points**:

- UMAP starts from an informed layout by default. Older t-SNE software started from random positions.
- A lesson for reading papers: when two methods are compared, check that the settings are comparable.
- Exercises 3 and 4 give the same warning in their output: with both methods, do not trust the distances between clusters.
- This slide can be skipped.
- If experts look bored: "scikit-learn made init='pca' the t-SNE default in version 1.2."
  **Transition**: "Let us put the three methods side by side."

---

## Slide 63: PCA, t-SNE or UMAP?

**Time**: ~1 min
**Talking points**:

- Interpretable axes are the strong point of PCA. You can say what PC1 means, but never what "UMAP 1" means.
- Ask the class: which one would you show to a regulator?
- If beginners look confused: "PCA for explaining, t-SNE for looking, UMAP for looking and reusing."
- If experts look bored: "For features in a later model, compare against plain PCA scores before you trust UMAP."
  **Transition**: "In Kailash, two tools share the work."

---

## Slide 64: Kailash Bridge: Reduce, Then Draw

**Time**: ~1 min
**Talking points**:

- Exercise 3 calls NumPy, scikit-learn and umap-learn directly, because you should see the SVD once. The engine gives the same results with less code.
- Use color= in scatter() to colour the points by cluster.
- If beginners look confused: "One tool makes the coordinates, the other makes the picture."
- If experts look bored: "Settings such as perplexity, n_neighbors and min_dist are passed through to the library underneath."
  **Transition**: "Good moment for a break. After it: the rows that fit nowhere."

---

## Slide 65: 4.4 Anomaly Detection & Ensembles

**Time**: ~0.5 min
**Talking points**:

- Back to the opening case: fraud is rare and mostly unlabelled.
- Two detectors first, then a way to combine them.
  **Transition**: "What do we mean by strange?"

---

## Slide 66: What Is an Anomaly?

**Time**: ~1 min
**Talking points**:

- The methods today look at one row at a time, so they find point anomalies.
- To catch the other two kinds, add columns first: time of day, or the number of payments in the last minute.
- The last box matters. An anomaly score is a reason to look, not a verdict.
- If beginners look confused: "An anomaly makes you say: that is odd. It does not tell you why."
- If experts look bored: "Good features turn contextual and collective anomalies into point anomalies."
  **Transition**: "The first detector has a clever idea: do not describe normal at all."

---

## Slide 67: Isolation Forest: Strange Points Are Easy to Isolate

**Time**: ~1.5 min
**Talking points**:

- The points are simulated. Each cut picks a random column and a random place in it.
- The red point is alone after two cuts. The blue points need many.
- No distances and no labels are needed, so it is fast even on large tables.
- If beginners look confused: "The lonely house at the edge of the map is easy to fence off."
- If experts look bored: "Each tree sees a small random sample, 256 rows by default. That makes it fast and stops anomalies from hiding each other."
  **Transition**: "Turn the number of cuts into a score."

---

## Slide 68: Isolation Forest: The Score

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Few cuts means a small exponent, so the score moves towards 1.
- c(n) is only a scale: it is the average depth in a random search tree with n rows.
- If your AUC in the lab is far below 0.5, you probably forgot the minus sign.
- If beginners look confused: "Close to 1: look at this one. Around 0.5 or lower: ordinary."
- If experts look bored: "Liu, Ting and Zhou, 2008. Because cuts follow the axes, correlated columns can hide anomalies. The extended version cuts at random angles."
  **Transition**: "The score is a ranking. Where do we draw the line?"

---

## Slide 69: Contamination: Where to Draw the Line

**Time**: ~1 min
**Talking points**:

- The lab data has 250 frauds in 50,000 rows, which is 0.5%. That is why the exercise uses 0.005.
- In real work you do not know this share. Start from how many cases people can check.
- Both detectors in scikit-learn use minus 1 for anomalies and 1 for normal rows.
- If beginners look confused: "The ranking says who is first in the queue. Contamination says how many get in."
- If experts look bored: "In effect you fix the alert rate and accept whatever precision comes with it."
  **Transition**: "The second detector compares each point with its neighbours."

---

## Slide 70: Local Outlier Factor: Lonely Compared with Whom?

**Time**: ~1 min
**Talking points**:

- The points are simulated. The red point is odd because its neighbours sit very close together.
- The green point is even further from its nearest neighbours, but in a loose group that is ordinary.
- LOF uses distances, so standardise first.
- If beginners look confused: "A house 500 metres from the next one is normal in the countryside and strange in a city."
- If experts look bored: "This is a relative density. DBSCAN uses an absolute one, which is why it struggles with mixed densities."
  **Transition**: "In three formulas."

---

## Slide 71: LOF: The Mathematics

**Time**: ~1 min (THEORY)
**Talking points**:

- Step 1 is the smoothing you saw in HDBSCAN: very small distances are rounded up.
- Step 2: small distances mean a high density.
- Step 3 compares. The example at the bottom is made up.
- In scikit-learn the sign is reversed again: negative_outlier_factor_. The exercise flips it.
- If beginners look confused: "Read only the three labels and the example."
- If experts look bored: "Breunig and colleagues, 2000. With novelty=False the model scores only the rows it was fitted on. For new rows, set novelty=True."
  **Transition**: "Two detectors, two opinions. How do we know which is better?"

---

## Slide 72: Judging a Detector When Fraud Is Rare

**Time**: ~1.5 min (THEORY)
**Talking points**:

- You know all of these from Module 3. The point here is the effect of rarity.
- 49,750 normal payments: a small percentage of a huge number is still many false alarms.
- Judge an average precision against the base rate. 0.10 sounds poor, but it is 20 times better than guessing at 0.005.
- If beginners look confused: "Of 1,000 alarms, 200 were real. That is what the team feels every day."
- If experts look bored: "Also look at precision at the number of alerts your team can handle. The exercise prints precision at 80% recall."
  **Transition**: "Can two detectors together beat each one alone?"

---

## Slide 73: Why Combine Detectors?

**Time**: ~1 min
**Talking points**:

- Different views of the same data are the source of the gain.
- If both detectors rank rows the same way, the ensemble only costs time.
- In the lab the improvement can be negative. That is a result, not an error.
- If beginners look confused: "Two witnesses who stood in different places tell you more than two who stood together."
- If experts look bored: "For averaging, the gain depends on the correlation between the errors, exactly as in a random forest."
  **Transition**: "Their scores have different scales. We must fix that first."

---

## Slide 74: Blending Scores Step by Step

**Time**: ~1.5 min (THEORY)
**Talking points**:

- An isolation score lies between 0 and 1, while LOF can be 1 or 50. Adding them raw would let LOF decide alone.
- The weights in the exercise use the same labels that later judge the result. In real work, set weights on one part of the data and judge on another.
- The example numbers are made up.
- If beginners look confused: "First convert both prices to the same currency, then take the average."
- If experts look bored: "Rank averaging ignores the size of the gaps, which makes it robust to extreme LOF values."
  **Transition**: "Blending is one of four ways to combine models."

---

## Slide 75: Four Ways to Combine Models

**Time**: ~1 min
**Talking points**:

- blend and stack take a list of different models. bag and boost take one model and make copies.
- All four methods in the engine need a target column.
- Exercise 4 uses blend. The other three are printed as a reminder.
- If beginners look confused: "Blend: average the judges. Stack: hire someone who knows which judge to believe."
- If experts look bored: "Bagging reduces variance. Boosting mainly reduces bias. Stacking can do either."
  **Transition**: "Stacking has a famous trap."

---

## Slide 76: Stacking Without Fooling Yourself

**Time**: ~1 min (THEORY)
**Talking points**:

- This is data leakage again, in a new place.
- A fold is one part of the training rows, as in cross-validation from Module 3.
- Ask what the small gain costs: every prediction now runs all base models.
- If beginners look confused: "Do not mark your own homework, and do not let the base models mark theirs."
- If experts look bored: "By default the engine uses logistic regression as the second model. A simple one is less likely to overfit."
  **Transition**: "Now the engine in Exercise 4."

---

## Slide 77: Kailash Bridge: EnsembleEngine

**Time**: ~1.5 min
**Talking points**:

- predict_proba returns one column per class. Column 1 is the class "fraud", hence [:, 1].
- "Soft" averages probabilities. "Hard" counts votes.
- The exercise computes its own AUC and average precision on the whole table, as the comment in the code explains.
- A wrapper, or adapter, is a common trick: it gives one object the interface that another one expects.
- If beginners look confused: "The wrapper is a travel plug: same electricity, different shape."
- If experts look bored: "A production version would call the fitted detector on the new rows. With LOF that needs novelty=True."
  **Transition**: "And if you have no labels at all?"

---

## Slide 78: No Labels? AnomalyDetectionEngine

**Time**: ~1 min
**Talking points**:

- The exercise uses EnsembleEngine, so that you see how blending works. In real work without labels, this engine is the shorter way.
- score_average gives equal weight to each detector.
- With score_average, result.labels marks every row with a combined score above 0.5, and the contamination setting changes nothing. So rank the scores and take as many as your team can check.
- With voting="majority" each detector votes with its own labels. There contamination does matter.
- If beginners look confused: "One call: several detectors, one combined score."
- If experts look bored: "Without labels you cannot compute an AUC. Check a sample of the top-ranked rows by hand."
  **Transition**: "So far every column was a number. What about text?"

---

## Slide 79: 4.5 NLP: Text to Topics

**Time**: ~0.5 min
**Talking points**:

- NLP stands for natural language processing: letting computers work with human language.
- The plan: turn text into numbers, then use the unsupervised methods you already know.
  **Transition**: "What do we want to find?"

---

## Slide 80: What Is a Topic?

**Time**: ~1 min
**Talking points**:

- The example words are made up for illustration.
- As with clusters, the algorithm returns word lists. The name is yours.
- Uses: sorting customer complaints, following news, organising research papers.
- If beginners look confused: "Sort a pile of newspaper cuttings into folders, then write a label on each folder."
- If experts look bored: "All these methods find word co-occurrence at some level. The difference is how much meaning they carry in."
  **Transition**: "The simplest way: count."

---

## Slide 81: Bag of Words: Just Count

**Time**: ~1 min
**Talking points**:

- The table is called a document-term matrix: documents in rows, terms in columns.
- Real collections have thousands of columns, and almost all entries are zero.
- Words such as "the" and "is" are called stop words. scikit-learn can remove them with stop_words="english".
- If beginners look confused: "Cut up the text, throw the words into a bag, count them."
- If experts look bored: "The matrix is stored in sparse form, so the zeros cost nothing."
  **Transition**: "How do we make the important words count more?"

---

## Slide 82: TF-IDF: Words That Matter

**Time**: ~1 min (THEORY)
**Talking points**:

- TF is large when the word is frequent in this document. IDF is large when few documents contain it.
- Multiply them, and only words that are frequent here and rare elsewhere stay large.
- A word in every document has IDF log(1) = 0 in the plain formula.
- If beginners look confused: "What makes this article different from all the others?"
- If experts look bored: "df(t) is the document frequency: the number of documents that contain t. TF-IDF is still a bag of words."
  **Transition**: "With numbers."

---

## Slide 83: TF-IDF: Worked Example

**Time**: ~1 min (THEORY)
**Talking points**:

- Go through one row in full: 3 divided by 200 is 0.015, times 5.3 is 0.079.
- In the lab, "singapore" appears in most of the toy texts, so its weight is low.
- Both settings appear in Exercise 5.
- If beginners look confused: "Frequent here, rare elsewhere: that is a good keyword."
- If experts look bored: "The base of the logarithm only rescales everything. It does not change the ranking."
  **Transition**: "Search engines improved this formula in two ways."

---

## Slide 84: BM25: TF-IDF for Search

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The table is for a document of average length and k1 = 1.2. The factor can never exceed 2.2.
- After the tenth mention, you already know what the article is about.
- BM25 is not part of Exercise 5. You meet it again in Module 5, when an AI system searches documents.
- If beginners look confused: "Saying a word a hundred times does not make the text a hundred times more relevant."
- If experts look bored: "BM25 is the default ranking in Apache Lucene. It is still a strong baseline for neural search."
  **Transition**: "Back to topics. Can we split the word table into topics?"

---

## Slide 85: NMF: Split the Table into Topics

**Time**: ~1.5 min (THEORY)
**Talking points**:

- argsort sorts from small to large and returns the positions. Take the last eight and reverse them.
- NMF is dimensionality reduction from 4.3, with the rule that nothing may be negative.
- The exercise shows it first on five toy sentences, then on the news if BERTopic is not installed.
- If beginners look confused: "Any smoothie is some amount of banana plus some amount of mango. Never minus a mango."
- If experts look bored: "It minimises the squared error of X minus WH. The problem is not convex, so the starting point matters."
  **Transition**: "All of this still treats 'happy' and 'glad' as unrelated."

---

## Slide 86: Word2Vec: Meaning from Company

**Time**: ~1.5 min
**Talking points**:

- Nobody tells the model that wine and water are drinks. It follows from the gaps they fit.
- This is called the distributional hypothesis.
- The king and queen example is real but was picked as a nice case. Many other analogies fail.
- If beginners look confused: "Tell me who your friends are, and I will tell you who you are. It works for words too."
- If experts look bored: "The vectors also absorb the prejudices of the text they were trained on."
  **Transition**: "How does it learn these numbers?"

---

## Slide 87: Word2Vec: How It Learns

**Time**: ~1 min (THEORY)
**Talking points**:

- The training data comes for free: every sentence contains its own answers.
- Sigma is the sigmoid function, which turns any number into a value between 0 and 1.
- m is the number of invented pairs, typically 5 to 20.
- If beginners look confused: "A quiz with one right card and five wrong cards. Much faster than searching the whole dictionary."
- If experts look bored: "Skip-gram with negative sampling implicitly factorises a shifted PMI matrix (Levy and Goldberg, 2014)."
  **Transition**: "Our unit is the article, not the word. We need one vector per document."

---

## Slide 88: From Words to Whole Documents

**Time**: ~1 min
**Talking points**:

- The two sentences say the same thing with different words. This is where counting fails.
- Pretrained means that somebody else trained the network on a lot of text. We only use it.
- Length matters less than direction for text vectors, which is why we use the cosine.
- If beginners look confused: "A sentence embedding is a position on a map of meanings."
- If experts look bored: "This model reads only the first 256 word pieces by default. The rest of a long article is ignored."
  **Transition**: "384 numbers for each article. You already know what to do with those."

---

## Slide 89: BERTopic: Everything You Learned, in One Pipeline

**Time**: ~2 min (THEORY)
**Talking points**:

- Embed: 4.5. Reduce: 4.3. Cluster: 4.1. Describe: TF-IDF. Four steps you have seen today.
- The number of topics is not set in advance. HDBSCAN finds it.
- The clusters come from meaning, and the word lists only describe them afterwards.
- If beginners look confused: "Place the articles on a map of meanings, circle the crowded places, and name each circle by its special words."
- If experts look bored: "Each step can be replaced: another embedding model, k-means for HDBSCAN, or a language model that writes the topic names."
  **Transition**: "Which settings matter?"

---

## Slide 90: BERTopic: Settings and Leftovers

**Time**: ~1 min
**Talking points**:

- Topic minus 1 is not a topic. Leave it out of counts and charts, as the exercise does.
- nr_topics counts topic minus 1 when it exists. So 7 gives six real topics plus the leftovers.
- reduce_topics merges finished topics. It does not compute the embeddings again, so it is quick.
- The first run downloads the embedding model, so students need a network connection.
- If beginners look confused: "min_topic_size is the min_cluster_size you know from HDBSCAN."
- If experts look bored: "UMAP is random, so two runs can give different topics. Pass a UMAP model with a fixed random_state to repeat a result."
  **Transition**: "BERTopic or NMF?"

---

## Slide 91: NMF or BERTopic?

**Time**: ~1 min
**Talking points**:

- As in Module 3: first a simple baseline, then the more complex method.
- A document about two subjects is a mix in NMF. BERTopic puts it in one place.
- If beginners look confused: "NMF counts words. BERTopic compares meanings."
- If experts look bored: "Latent Dirichlet allocation, LDA, is the classical probabilistic alternative with topic mixtures."
  **Transition**: "Which topics are any good? Again there is no answer key."

---

## Slide 92: Topic Coherence: NPMI

**Time**: ~2 min (THEORY)
**Talking points**:

- NPMI stands for normalised pointwise mutual information.
- By chance: if two words were independent, multiply their shares. 0.1 times 0.1 is 0.01.
- Plus 1 means always together, 0 means as often as chance, minus 1 means never together.
- The example shares are made up.
- In the lab, many topics score close to 1. That is not normal. A program filled in a few templates to write these articles, so the same words always come together. Expect much less from real news.
- If beginners look confused: "Do these words really go around together, or did we just put them on the same list?"
- If experts look bored: "Chang and colleagues (2009) found that models with better held-out likelihood can have topics that people find less meaningful. That is why we measure coherence."
  **Transition**: "News has dates. How do topics change?"

---

## Slide 93: Topics over Time

**Time**: ~1 min
**Talking points**:

- The filter removes topic minus 1, the leftovers.
- over("year_month") is the window function from Module 1: the sum within each month.
- The exercise compares the first three months with the last three.
- If beginners look confused: "What share of the front page did this subject get?"
- If experts look bored: "Fitting topics on all months and then splitting by date assumes that a topic's vocabulary stays the same."
  **Transition**: "Draw it with a tool you know."

---

## Slide 94: Kailash Bridge: Drawing Topics

**Time**: ~0.5 min
**Talking points**:

- metric_comparison takes a dictionary of dictionaries: name, then measure, then value. You used it for clusters and detectors too.
- Close 4.5 with the feature idea: text has become columns.
  **Transition**: "Your models are built. Now they meet the real world, and the world moves."

---

## Slide 95: 4.6 Drift Monitoring

**Time**: ~0.5 min
**Talking points**:

- Until now the work ended with a good score. From here on we think about what happens afterwards.
  **Transition**: "Why would a good model become a bad one?"

---

## Slide 96: Why Models Degrade

**Time**: ~1.5 min
**Talking points**:

- P(X) is the distribution of the inputs. P(Y | X) is the distribution of the answer for given inputs.
- Exercise 6 simulates the first kind: it lowers the incomes and raises the debts.
- DriftMonitor compares inputs. It cannot see concept drift. Say this clearly, because it is often misunderstood.
- If beginners look confused: "A map does not change when a road is closed. It is simply wrong from that day on."
- If experts look bored: "There is also label shift, where P(Y) changes. A rise in fraud attempts is an example."
  **Transition**: "So we compare today's inputs with the inputs from training."

---

## Slide 97: Reference and Current

**Time**: ~1 min
**Talking points**:

- The curves are a sketch. In practice you compare each input column separately.
- The unchanged version is a control. A good monitor must stay quiet on it.
- Keep the reference data with the model. Without it you cannot check anything later.
- If beginners look confused: "Take a photo on the day the model was trained, and hold it next to today's view."
- If experts look bored: "The control also shows the rate of false alarms of your setup."
  **Transition**: "First number: PSI."

---

## Slide 98: PSI: Population Stability Index

**Time**: ~1.5 min (THEORY)
**Talking points**:

- For each bin: the difference in share, times the logarithm of the ratio. Both have the same sign, so every term is zero or positive.
- The limits 0.1 and 0.25 are a convention from credit scoring. They are not a law of nature.
- DriftMonitor uses 10 bins of equal width over the range of the reference data.
- If beginners look confused: "How many people moved from one income band to another?"
- If experts look bored: "PSI is the sum of the two KL divergences, one in each direction."
  **Transition**: "Work one out."

---

## Slide 99: PSI by Hand

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Work through the first row: 0.40 minus 0.25 is 0.15. Times 0.47 is 0.071.
- The products tell you where the change is. That is more useful than the total.
- PSI grows quickly. The exercise notes that a 20% fall in income would already count as severe.
- If beginners look confused: "Look for the row with the largest product. That is where people moved."
- If experts look bored: "PSI depends on the number of bins and their edges, so compare values only within one setup."
  **Transition**: "The second number needs no bins."

---

## Slide 100: The KS Test

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The curve F climbs from 0 to 1. If two curves lie on top of each other, the data is alike.
- The p-value is the one from Module 2, with the same meaning and the same traps.
- Use both: KS to notice, PSI to judge the size.
- If beginners look confused: "Line up both groups from smallest to largest and look for the widest gap between the lines."
- If experts look bored: "KS is most sensitive in the middle of the distribution. Changes in the tails need another test, such as Anderson-Darling."
  **Transition**: "Those traps are real. Look at what happens in a monitor."

---

## Slide 101: Two Traps with p-Values in Monitoring

**Time**: ~1 min
**Talking points**:

- This explains a result in Exercise 6: the unchanged data can still show one or two "drifted" columns.
- The multiple testing problem is from Module 2. The Bonferroni correction would be one way out.
- The table shows example values.
- If beginners look confused: "If you roll a die 33 times, some rare results will appear. That is not news."
- If experts look bored: "The columns are correlated, so the number of false alarms varies more than a binomial model suggests."
  **Transition**: "Now the engine that does all this."

---

## Slide 102: Kailash Bridge: DriftMonitor

**Time**: ~1.5 min
**Talking points**:

- await is there because the engine talks to a database. In a script, wrap the calls in an async function and use asyncio.run, as the exercise does.
- The reports stay in the database. The reference data lives in the memory of the program, so set it again after a restart.
- feature_columns must contain the inputs only: no target, no customer number.
- If beginners look confused: "Three steps: open the notebook, store the photo, compare."
- If experts look bored: "For text columns the monitor computes PSI per category and skips the KS test."
  **Transition**: "What does the report tell you?"

---

## Slide 103: Reading a Drift Report

**Time**: ~1 min
**Talking points**:

- drift_detected reacts to your settings. drift_type always uses 0.1 and 0.25.
- With 33 columns, the word "any" is a low bar. That is why the severity matters.
- Students will probably meet this case in their own output.
- If beginners look confused: "One light says 'something moved'. The other says how much."
- If experts look bored: "For alerts, a rule on the severity is usually calmer than one on overall_drift_detected."
  **Transition**: "Inputs are only half of the story."

---

## Slide 104: Watching the Results, Not Only the Inputs

**Time**: ~1 min (THEORY)
**Talking points**:

- Only the third line can reveal concept drift, because only there do you compare with the truth.
- check_performance compares accuracy and weighted F1 with your baseline. The limit is performance_threshold, 0.1 by default.
- Exercise 6 uses only the input checks. This is the next step in real work.
- If beginners look confused: "The smoke detector warns you early. Only looking tells you whether there is a fire."
- If experts look bored: "In between, you can estimate performance without labels from calibrated scores, under assumptions."
  **Transition**: "The alarm rings. What now?"

---

## Slide 105: After the Alarm: A Plan

**Time**: ~1 min
**Talking points**:

- Step 1 saves the most time. Many alarms are data errors, not changes in the world.
- Do not retrain blindly: if the new data is broken, you teach the model the error.
- Step 5 is easy to forget. Retraining without a new reference gives an alarm that never stops.
- The MAS guidelines are supervisory expectations, not a law. The part on life-cycle controls, which includes monitoring, takes effect by 7 October 2028.
- Module 6 returns to monitoring as a duty, with governance rules and records.
- If beginners look confused: "First check that the thermometer works. Then call the doctor."
- If experts look bored: "Choose the threshold by how fast you can react. A strict limit is useless if retraining takes three months."
  **Transition**: "One blind spot is left."

---

## Slide 106: When Every Column Looks Fine

**Time**: ~1 min (ADVANCED)
**Talking points**:

- This uses supervised learning to solve an unsupervised question.
- DriftMonitor does not include this check. You can build it with TrainingPipeline.
- This slide can be skipped.
- If experts look bored: "Maximum mean discrepancy is the kernel alternative. ADWIN: Bifet and Gavalda, 2007."
  **Transition**: "We can now build models and watch them. Next: a new kind of model."

---

## Slide 107: 4.7 Deep Learning Foundations

**Time**: ~0.5 min
**Talking points**:

- One lesson, from a single neuron to a small network for images. Module 7 takes a full day for the same ground.
- The aim today: read and run the training code in Exercise 7 and know what each line is for.
  **Transition**: "Everything is built from one small part."

---

## Slide 108: The Neuron

**Time**: ~1 min
**Talking points**:

- Weights and biases together are called the parameters.
- In PyTorch, nn.Linear(4, 1) is the weighted sum of four inputs. The sigmoid is a separate step.
- z, the value before the sigmoid, is called a logit.
- If beginners look confused: "Each input gets a volume knob. Learning means turning the knobs."
- If experts look bored: "The biological comparison is loose. It is better to see a neuron as a linear map plus a non-linear function."
  **Transition**: "How do we know whether the knobs are set well?"

---

## Slide 109: Loss: How Wrong Is the Network?

**Time**: ~1 min (THEORY)
**Talking points**:

- Remember 0.69. A yes/no model whose loss stays there has learned nothing.
- This is the same loss as for logistic regression in Module 3.
- Combining sigmoid and logarithm in one function is numerically safer, for the same reason as the log trick in EM.
- If beginners look confused: "Being wrong costs. Being wrong and confident costs a lot."
- If experts look bored: "It is the negative log-likelihood of a Bernoulli variable, so minimising it is maximum likelihood again."
  **Transition**: "Now make the loss smaller, step by step."

---

## Slide 110: Gradient Descent: Walk Downhill

**Time**: ~1 min
**Talking points**:

- The partial derivative is a slope. Minus the slope points downhill.
- The learning rate is the first setting to check when training goes wrong.
- 4,000 training images in batches of 64 make 63 steps per epoch.
- If beginners look confused: "You are on a hill in fog. Feel the slope under your feet, take a step down, repeat."
- If experts look bored: "The noise of small batches can even help the network generalise."
  **Transition**: "What can one neuron not do?"

---

## Slide 111: XOR: Why One Neuron Is Not Enough

**Time**: ~1.5 min
**Talking points**:

- In Exercise 7 a single layer stays near 50% accuracy on an XOR-like task. One hidden layer with 16 neurons then learns it.
- Try it on the board: no straight line puts both orange points on one side and both blue points on the other.
- If beginners look confused: "One straight cut is not enough. A hidden layer lets the network cut twice and combine the answers."
- If experts look bored: "Minsky and Papert analysed this limit in 1969."
  **Transition**: "One detail is essential: something between the layers must bend."

---

## Slide 112: ReLU: The Bend That Makes It Work

**Time**: ~1 min
**Talking points**:

- ReLU stands for rectified linear unit. It is the usual choice for hidden layers.
- Without the bend, depth is useless. With it, each layer can build on the one before.
- If beginners look confused: "Folding paper: with straight cuts and enough folds you can make almost any shape."
- If experts look bored: "Cybenko proved it for sigmoids in 1989. Telgarsky (2016) shows functions for which shallow networks need exponentially more neurons than deep ones."
  **Transition**: "We need the slope for every weight, also for those deep inside."

---

## Slide 113: Backpropagation: Pass the Blame Back

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Backpropagation is the chain rule plus good bookkeeping. Nothing is computed twice.
- The remembered values are why training needs much more memory than prediction.
- Module 7 derives it for whole layers and lets you check it against numerical slopes.
- If beginners look confused: "The cake is too salty. Ask the baker, who asks the helper, who asks the shop. Each passes on a share of the blame."
- If experts look bored: "This is reverse-mode automatic differentiation, efficient because there are many inputs and one output."
  **Transition**: "One neuron, real numbers."

---

## Slide 114: Backpropagation by Hand: One Neuron

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Forward: 0.5 times 2 is 1. The sigmoid of 1 is 0.731. Minus ln(0.731) is 0.313.
- Backward: the error, minus 0.269, times the input, 2.
- This is the formula at the top of Exercise 7: slope for W = (prediction minus truth) times x.
- Check at the end: the loss really became smaller.
- If beginners look confused: "Error times input. If the input was 0, this weight was not to blame."
- If experts look bored: "The clean cancellation is why sigmoid is paired with cross-entropy and not with squared error."
  **Transition**: "With many layers, the product becomes long. That causes trouble."

---

## Slide 115: When Gradients Vanish or Explode

**Time**: ~1 min (THEORY)
**Talking points**:

- The table ignores the weights to keep it simple. The full product contains them too.
- You will see each remedy in the code: nn.ReLU, nn.BatchNorm2d, the ResBlock class and clip_grad_norm_.
- The exercise plots the size of the gradient per epoch. A steady line is a good sign.
- If beginners look confused: "A whispered message through twenty people is either lost or turned into a shout."
- If experts look bored: "Good starting weights, He or Xavier, are the fifth remedy. PyTorch sets sensible ones by default."
  **Transition**: "Next: networks for images."

---

## Slide 116: Convolution: One Small Detector, Used Everywhere

**Time**: ~1.5 min
**Talking points**:

- The kernel is the small grid of weights. It slides over the image, and at each place it is multiplied with the pixels and added up.
- The result is a feature map: large values where the pattern was found. 32 kernels give 32 feature maps, called channels.
- 32 kernels with 9 weights and 1 bias each make 320 numbers.
- If beginners look confused: "Slide a small stencil over the photo and note where it fits."
- If experts look bored: "Sharing weights builds in the assumption that a pattern means the same thing everywhere: translation equivariance."
  **Transition**: "Then make the picture smaller and look again."

---

## Slide 117: The Other Building Blocks

**Time**: ~1 min
**Talking points**:

- Images in PyTorch have four dimensions: number of images, channels, height, width. In short N, C, H, W.
- Dropout is active only in training mode. That is one reason for model.train() and model.eval().
- If beginners look confused: "Look closely, step back, look again, step back again. Then decide."
- If experts look bored: "Zeiler and Fergus (2014) made these learned detectors visible."
  **Transition**: "Two more parts make deep networks trainable. The first is batch normalisation."

---

## Slide 118: Batch Normalisation

**Time**: ~1 min (THEORY)
**Talking points**:

- For images, each channel is normalised over all pixels and all images in the batch.
- Epsilon is a tiny number that prevents division by zero.
- Forgetting eval() is one of the most common errors in deep learning code.
- If beginners look confused: "After each step, reset the scale to zero."
- If experts look bored: "Ioffe and Szegedy, 2015. With very small batches the statistics become noisy, and group or layer normalisation works better."
  **Transition**: "The second part made networks with 100 layers possible."

---

## Slide 119: The Residual Block: Take a Short Cut

**Time**: ~1 min (THEORY)
**Talking points**:

- Worse on the training data means that it is not overfitting. The deep network was simply too hard to train.
- In the ResBlock of Exercise 7, look for the line: return torch.relu(out + residual).
- Input and output must have the same shape, otherwise you cannot add them.
- If beginners look confused: "Editing a text is easier than writing a new one. The block only suggests changes."
- If experts look bored: "In matrix form the 1 is the identity. An ensemble of residual networks reached 3.57% top-5 error on ImageNet in 2015."
  **Transition**: "Put all the parts together."

---

## Slide 120: The Network in Exercise 7

**Time**: ~1 min
**Talking points**:

- Follow the shapes from left to right. Shape errors are the most common errors when building a network.
- 64 channels times 4 times 4 is 1,024, the input of the first linear layer.
- The exercise is about building, training and exporting. Real medical images come with privacy rules.
- Training loss may still fall: the network memorises noise. The validation loss does not follow.
- If beginners look confused: "Practise the recipe with play dough before you use real ingredients."
- If experts look bored: "This shows memorisation nicely: random labels can be fitted, but nothing carries over to new data."
  **Transition**: "How do we train it?"

---

## Slide 121: AdamW and Cosine Annealing

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The optimiser is the rule that turns gradients into steps. The schedule changes the learning rate over time.
- AdamW with a learning rate of 0.001 is a good first choice.
- The exercise draws this curve from the recorded rates.
- If beginners look confused: "Drive fast on the motorway and slowly into the parking space."
- If experts look bored: "AdamW: Loshchilov and Hutter. The decay is applied to the weights directly, not mixed into the gradient as in Adam with L2."
  **Transition**: "Here is the whole loop."

---

## Slide 122: The Training Loop, Line by Line

**Time**: ~1.5 min
**Talking points**:

- Four steps in the middle: forward, loss, backward, step. Every network you will ever train uses them.
- evaluate stands for the validation loop that the exercise writes out in full.
- Clipping comes after backward and before step. In the exercise, the gradient size is recorded before it is clipped.
- If beginners look confused: "Predict, measure, blame, correct. Repeat a thousand times."
- If experts look bored: "Adding up gradients on purpose, over several small batches, is a known trick to imitate a larger batch."
  **Transition**: "While it runs, watch the curves."

---

## Slide 123: Kailash Bridge: Reading the Curves

**Time**: ~1 min
**Talking points**:

- Validation loss is the loss on images that the network was not trained on.
- Before you change the network, check a few inputs and labels by eye. Most problems are in the data.
- training_history is the general line chart you used for the scree plot.
- If beginners look confused: "Training loss is the practice test, validation loss is the real exam."
- If experts look bored: "Validation loss can sit below training loss early on, because dropout is active only in training."
  **Transition**: "The network is trained. Can somebody use it without PyTorch?"

---

## Slide 124: ONNX: A Common File Format for Models

**Time**: ~1 min
**Talking points**:

- The exporter runs the model once on example images and records each step. That is called tracing.
- Tracing sees only the path taken by the example. An if-statement that depends on the data would be frozen.
- ONNX Runtime does fusing and folding when it loads the file.
- If beginners look confused: "It is the PDF of machine learning."
- If experts look bored: "Fusing Conv and BatchNorm is exact in eval mode, because BatchNorm is then a fixed linear map."
  **Transition**: "A file that exists is not yet a file that is right."

---

## Slide 125: Kailash Bridge: Check, Export, Compare

**Time**: ~1 min
**Talking points**:

- best_effort means: it usually works, so test the result.
- dynamic_axes lets the number of images change from call to call. Without it, the file accepts only the batch size of the example.
- Step 3 is the important one. Tiny differences in the last decimals are normal, therefore a tolerance.
- If beginners look confused: "Translate the text, then ask someone to translate it back and compare."
- If experts look bored: "Forgetting eval() before the export freezes the wrong BatchNorm behaviour. Step 3 catches it."
  **Transition**: "Now put a model where others can reach it."

---

## Slide 126: 4.8 Capstone: Inference + Nexus

**Time**: ~0.5 min
**Talking points**:

- Inference is the word for using a trained model to make predictions.
- We return to the credit model from Module 3 and put it into service.
  **Transition**: "Here is the whole route."

---

## Slide 127: From a Notebook to a Service

**Time**: ~1.5 min
**Talking points**:

- Follow the arrows once from left to right. Exercise 8 builds this chain, apart from DriftMonitor, which you know from Exercise 6.
- TrainingPipeline and ModelRegistry are from Module 3. Two boxes are new: InferenceServer and Nexus.
- If beginners look confused: "A recipe in your drawer feeds nobody. This is the restaurant: kitchen, menu and waiter."
- If experts look bored: "Think about where each part can fail, and how you would notice."
  **Transition**: "Start with training and registering."

---

## Slide 128: Train and Register in One Step

**Time**: ~1.5 min
**Talking points**:

- Holdout means one fixed split into training and test rows.
- The column that is in the data but not in the schema, "default", is the target.
- The registry also tries to convert the model to ONNX. Look at onnx_status in the output.
- If beginners look confused: "One order form: which data, which model, how to test it, and what to call it."
- If experts look bored: "The signature checks names and types of the inputs. It does not check whether the values are plausible."
  **Transition**: "The model has a version. May it be used?"

---

## Slide 129: The Model's Life: Stages in the Registry

**Time**: ~1 min
**Talking points**:

- You used the registry in Module 3. The exercise goes directly from staging to production, which the registry allows.
- In a real project, use the shadow stage: compare both models on live requests before you switch.
- If beginners look confused: "Trainee, then trainee with a supervisor, then employee, then retired."
- If experts look bored: "Shadow mode tests the system and the predictions, but not how people react to them."
  **Transition**: "Now the server."

---

## Slide 130: Kailash Bridge: InferenceServer

**Time**: ~1.5 min
**Talking points**:

- The cache holds models, not answers. The same request is computed again each time.
- Without warm_cache, the first customer waits while the model is loaded.
- result.inference_path says whether ONNX or the original model answered.
- The example values are made up.
- If beginners look confused: "warm_cache switches the oven on before the first guest arrives."
- If experts look bored: "Report the 95th or 99th percentile of the response time, not the mean. A few slow answers are what users notice."
  **Transition**: "Which version answers? You decide that."

---

## Slide 131: Which Version Is Answering?

**Time**: ~1 min (THEORY)
**Talking points**:

- The exercise has only one version, so it calls predict without a number and gets the latest one. In a real service, name the version.
- The registry knows which version has which stage. Your code asks for the stage and passes the number on.
- To go back after a promotion: the old version is now archived, and from there the registry allows only staging. So promote it to staging first, then to production.
- If beginners look confused: "Write the version on the order, and you know what arrives."
- If experts look bored: "To shift traffic gradually, choose the version by a hash of the customer number."
  **Transition**: "Now open the door to the outside."

---

## Slide 132: Nexus: One Function, Several Doors

**Time**: ~1.5 min
**Talking points**:

- The line that starts with @ is a decorator. It registers the function below it.
- API stands for application programming interface: a way for one program to ask another.
- The other exercises start with a "future import" for annotations. Do not add it to this file, because Nexus needs the real types.
- The exercise does not start the server, because it would keep running.
- If beginners look confused: "One kitchen, two doors: a counter for programs and a hatch for people who type commands."
- If experts look bored: "Keeping the logic in a plain function makes it easy to test and to move."
  **Transition**: "How does a caller use it?"

---

## Slide 133: Calling the Service

**Time**: ~1 min
**Talking points**:

- POST means: send data and get an answer. localhost:8000 is your own computer, door number 8000.
- curl is a small program that sends web requests. A phone app or a website would send the same request.
- If the log mentions MCP when you register the handler, do not rely on it.
- If beginners look confused: "curl is the web browser for people who like the keyboard."
- If experts look bored: "The handler is wrapped in a Kailash workflow, hence the path /workflows/.../execute."
  **Transition**: "Everybody who can reach this address can ask. Should they?"

---

## Slide 134: Who May Ask, and Who Is Responsible?

**Time**: ~1 min
**Talking points**:

- Discuss the first question with the class. Would you let marketing see default probabilities?
- PACT is the governance framework of the Kailash platform. It comes in Module 6.
- The last task in Exercise 8 is this discussion, without code.
- If beginners look confused: "You built the shop. Now decide who gets a key."
- If experts look bored: "Logging predictions creates a new store of personal data. It needs rules of its own."
  **Transition**: "That was the last lesson. Let us put the pieces together."

---

## Slide 135: Kailash Engines in Module 4

**Time**: ~0.5 min
**Talking points**:

- One reference table, then the lab.
  **Transition**: "Keep this table next to you in the lab."

---

## Slide 136: Theory to Engine: The Whole Module

**Time**: ~1 min
**Talking points**:

- Read one line aloud as an example, then leave the table as a reference.
- The last column is honest about what the engines do not cover in the installed version.
  **Transition**: "Now it is your turn."

---

## Slide 137: Lab Setup: Eight Exercises

**Time**: ~1.5 min
**Talking points**:

- The questions on the right are the ones to bring to the discussion.
- Exercises 3, 4 and 5 use umap-learn and bertopic if they are installed, and a simpler method if not.
- Tell students to keep their output. The quiz asks about it.
- If beginners look confused: "Do Exercise 1 completely before you look at the others."
- If experts look bored: "Extra task: add a domain classifier to Exercise 6."
  **Transition**: "Before the lab, three situations to discuss."

---

## Slide 138: Discussion: One Customer in Nine Is Noise

**Time**: ~4 min
**Talking points**:

- Give pairs two minutes, then collect answers. There is no single right one.
- Good points: the purpose decides the method. "No group" can be a segment of its own. Test the stability by clustering random parts of the data.
- The last question matters: a cluster can stand in for a protected characteristic, although nobody put that column in.
- If beginners look confused: "Ask what happens to a customer who is in the wrong group."
- If experts look bored: "Compare the group profiles before and after you add the noise customers. How far do they move?"
  **Transition**: "Second situation: the alarm at night."

---

## Slide 139: Discussion: The Alarm at 3 a.m.

**Time**: ~4 min
**Talking points**:

- One column alone suggests a data problem: a changed unit, a new form, a missing file. Check the pipeline first.
- A possible middle way: let people decide the affected cases until morning.
- The loans of the night need a second look, with the correct data. Somebody must know which ones they were, so keep a record of every decision.
- Checking less often hides the problem for longer. It does not make it smaller. How often to check depends on how much damage a bad month can do.
- If beginners look confused: "First question: did the world change, or did our file change?"
- If experts look bored: "Ask who is allowed to stop the model at 3 a.m. If nobody knows, that is the real finding."
  **Transition**: "Third: choose the tool."

---

## Slide 140: Discussion: The Right Tool

**Time**: ~3 min
**Talking points**:

- Let the class fill in the right column. Several answers are possible. The reason counts.
- Possible answers: topics with NMF, then BERTopic. Isolation Forest, with a person checking the top of the list. A PCA picture coloured by cluster, plus a profile table.
- And: PCA scores as inputs. A Gaussian mixture. InferenceServer behind a Nexus handler, with login.
- If beginners look confused: "Start from the question at the top of each lesson in the roadmap."
- If experts look bored: "For the sensor data, ask about contextual and collective anomalies. Time matters there."
  **Transition**: "Let us collect what to remember."

---

## Slide 141: What Everyone Should Remember

**Time**: ~1.5 min
**Talking points**:

- Read each line and ask for one example from today.
- If students remember only one thing: check whether the structure is real.
  **Transition**: "For those who followed the maths."

---

## Slide 142: If You Followed the Math

**Time**: ~1 min (THEORY)
**Talking points**:

- A summary, not a new derivation. Students can go back to the blue slides.
- Point out how often the same ideas return: weighted averages, KL divergence, logarithms for safety.
  **Transition**: "And for the experts."

---

## Slide 143: For the Experts

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Each line is a starting point for further reading. This slide can be skipped.
  **Transition**: "Where are you now in the course?"

---

## Slide 144: Kailash Engines After Module 4

**Time**: ~1 min
**Talking points**:

- The green line is today.
- DriftMonitor, InferenceServer and Nexus come back in Modules 5 and 6.
  **Transition**: "What comes next?"

---

## Slide 145: Preview: Module 5, LLMs, AI Agents & RAG Systems

**Time**: ~1 min
**Talking points**:

- RAG stands for retrieval-augmented generation: first find the text, then answer from it.
- The capstone of Module 5 puts a protected credit API in front of an agent. It continues where Exercise 8 stops.
  **Transition**: "One last practical point: the quiz."

---

## Slide 146: Assessment Preview

**Time**: ~1 min
**Talking points**:

- The quiz tests the decisions, not the definitions.
- Best preparation: explain your own output from each exercise to a neighbour.
  **Transition**: "Back to the question from the first slide."

---

## Slide 147: Module 4 Complete

**Time**: ~0.5 min
**Talking points**:

- Ask two or three students to answer the question. Listen for: a ranking and not a yes or no, precision at the number of cases people can check, drift monitoring.
- Then send them to Exercise 1.
  **Transition**: "Open modules/ascent04/local/ex_1.py and start."

---

## Time Budget

| Section                                | Slides  | Time         |
| -------------------------------------- | ------- | ------------ |
| Opening                                | 1-10    | ~13.5 min    |
| 4.1 Clustering                         | 11-30   | ~25 min      |
| 4.2 EM & Gaussian Mixture Models       | 31-45   | ~18 min      |
| 4.3 Dimensionality Reduction           | 46-64   | ~22 min      |
| 4.4 Anomaly Detection & Ensembles      | 65-78   | ~16 min      |
| 4.5 NLP: Text to Topics                | 79-94   | ~18.5 min    |
| 4.6 Drift Monitoring                   | 95-106  | ~14 min      |
| 4.7 Deep Learning Foundations          | 107-125 | ~21.5 min    |
| 4.8 Capstone: Inference + Nexus        | 126-134 | ~10.5 min    |
| Engine map, lab, discussion, synthesis | 135-147 | ~21 min      |
| **Total**                              | 1-147   | **~180 min** |

**If time runs short**, skip the ADVANCED slides first:

- Slide 23: The Eigengap: A Hint for k
- Slide 30: Are the Clusters Real?
- Slide 41: Why EM Works: The ELBO
- Slide 62: Does UMAP Really Keep the Big Picture?
- Slide 106: When Every Column Looks Fine
- Slide 143: For the Experts

**Best break point**: after the last slide of 4.3, about half way through.
