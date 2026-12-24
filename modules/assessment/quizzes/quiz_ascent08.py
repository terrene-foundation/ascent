# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 8 — AI-Resilient Assessment Questions

NLP & Transformers
Covers: Text preprocessing, TF-IDF and BM25, word embeddings, sequence models,
        attention, transformers, text classification with AutoMLEngine, NLP
        pipeline capstone
"""

QUIZ = {
    "module": "ASCENT08",
    "title": "NLP & Transformers",
    "questions": [
        # ── Lesson 1: Text preprocessing ─────────────────────────────────────
        {
            "id": "8.1.1",
            "lesson": "8.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "You train a BPE tokeniser on five words with these counts:\n"
                "\n"
                "  hug 10, pug 5, pun 12, bun 4, hugs 5\n"
                "\n"
                "At the start every letter is its own token. Which pair of letters does BPE "
                "merge first?"
            ),
            "options": [
                'A) "u" and "g", which stand side by side 20 times',
                'B) "p" and "u", which stand side by side 17 times',
                'C) "u" and "n", which stand side by side 16 times',
                'D) "h" and "u", because "hug" is the first word in the list',
            ],
            "answer": "A",
            "explanation": (
                'BPE always merges the most frequent pair. "ug" occurs in hug (10), pug (5) '
                'and hugs (5), so 20 times. "pu" occurs 5 + 12 = 17 times, "un" 12 + 4 = 16 '
                'times, and "hu" 10 + 5 = 15 times. After the merge, "ug" is one token and '
                "the counting starts again."
            ),
            "learning_outcome": "Work out the first merge of a BPE tokeniser",
        },
        {
            "id": "8.1.2",
            "lesson": "8.1",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                'In Exercise 1, simple_stem turns "studies" into "studi", and the lemma '
                'table turns "better" into "good". You build a search box for HDB news. '
                "Which statement is right?"
            ),
            "options": [
                "A) Stems and lemmas are the same thing with two names.",
                'B) The stemmer also turns "better" into "good", if it runs twice.',
                (
                    'C) A stem such as "studi" is a good search key, but do not show it to '
                    "readers."
                ),
                "D) A lemma table needs no words, because it works with rules only.",
            ],
            "answer": "C",
            "explanation": (
                "A stemmer cuts endings with simple rules. The result need not be a real "
                "word, but all forms of a word should end up with the same key. A lemma is "
                "the dictionary form, and it needs a table or a model that knows the word. "
                'No rule about endings can turn "better" into "good".'
            ),
            "learning_outcome": "Choose between stemming and lemmatisation",
        },
        {
            "id": "8.1.3",
            "lesson": "8.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                'Your model reads product reviews. A new product called "SnackLite" '
                "appears, and this word was not in the training text. What happens with a "
                "word tokeniser, and what with BPE?"
            ),
            "options": [
                "A) Both give an unknown token, because neither has seen the word.",
                (
                    "B) The word tokeniser learns the new word at once. BPE must be trained "
                    "again."
                ),
                "C) Both split the word into single letters, because it is rare.",
                "D) The word tokeniser gives an unknown token. BPE uses smaller pieces.",
            ],
            "answer": "D",
            "explanation": (
                "A word tokeniser has a fixed list of words, and everything else becomes "
                "one unknown token. BPE starts from single letters, so it can build almost "
                'any word from pieces, for example "sn", "ack" and "lite". The pieces keep '
                "some of the meaning. BERT and GPT models use subword tokens for this "
                "reason."
            ),
            "learning_outcome": "Explain how subword tokens handle unknown words",
        },
        # ── Lesson 2: Bag of words, TF-IDF and BM25 ──────────────────────────
        {
            "id": "8.2.1",
            "lesson": "8.2",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                'A collection holds 1,000 speeches. "Singapore" occurs in 999 of them and '
                '"CPF" in 9. The course uses IDF = ln((N + 1) / (df + 1)) + 1. One speech '
                "contains both words equally often. How do their TF-IDF weights compare?"
            ),
            "options": [
                'A) The weight of "CPF" is 111 times as large.',
                'B) The weight of "CPF" is about 5.6 times as large.',
                (
                    "C) Both weights are the same, because both words occur equally often in "
                    "the speech."
                ),
                (
                    'D) The weight of "Singapore" is larger, because it is the more common '
                    "word."
                ),
            ],
            "answer": "B",
            "explanation": (
                'For "Singapore": ln(1001 / 1000) + 1 = 1.001. For "CPF": ln(1001 / 10) + 1 '
                "= 5.61. The part from the speech itself is equal, so the IDF decides. A "
                "word that is in almost every speech says little about any single one. The "
                "logarithm keeps the difference from growing to 111 times."
            ),
            "learning_outcome": "Compute and explain IDF weights",
        },
        {
            "id": "8.2.2",
            "lesson": "8.2",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                'You search for "CPF" with BM25 (k1 = 1.5). Document A has the word 10 '
                "times and document B 20 times. Both have average length. The term part of "
                "the score is 2.174 for A and 2.326 for B. Why is B not twice as good?"
            ),
            "options": [
                (
                    "A) BM25 counts a word only once per document, and the difference is "
                    "rounding."
                ),
                "B) Document B is punished because it is longer than document A.",
                "C) The IDF of the word is lower in document B than in document A.",
                "D) BM25 lets the effect of repeated words level off.",
            ],
            "answer": "D",
            "explanation": (
                "The term part is tf x (k1 + 1) / (tf + k1) for a document of average "
                "length. It rises quickly at first and can never pass k1 + 1 = 2.5. So 20 "
                "mentions count only 7% more than 10. That stops a text from winning by "
                "repeating a word. IDF belongs to the word and is the same for both "
                "documents."
            ),
            "learning_outcome": "Explain term saturation in BM25",
        },
        {
            "id": "8.2.3",
            "lesson": "8.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "For one query, bag of words gives its top document a score of 0.61, TF-IDF "
                'gives 0.34 and BM25 gives 7.9. A student writes: "BM25 is the best '
                'method." What is missing?'
            ),
            "options": [
                (
                    "A) Nothing, because the method with the highest score finds the best "
                    "documents."
                ),
                "B) A second query, because two queries are enough to average the scores.",
                "C) Judgements of which documents are relevant for the query",
                "D) The number of documents, because BM25 divides by it at the end.",
            ],
            "answer": "C",
            "explanation": (
                "Cosine similarity lies between 0 and 1 here, and a BM25 score has no upper "
                "limit, so the numbers cannot be compared. To compare the methods, people "
                "mark which documents are relevant for a set of queries. Then you count how "
                "many relevant ones each method puts at the top."
            ),
            "learning_outcome": "Explain what is needed to compare search methods",
        },
        # ── Lesson 3: Word embeddings ────────────────────────────────────────
        {
            "id": "8.3.1",
            "lesson": "8.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "After training Word2Vec on the news articles, the nearest neighbour of "
                '"rose" is "fell". A student thinks that the training failed, because the '
                "words mean the opposite. What do you say?"
            ),
            "options": [
                "A) It is normal: both words stand in the same places in a sentence.",
                "B) The training failed, so more epochs will move the two words apart.",
                "C) The vectors are fine, but cosine similarity must be multiplied by -1.",
                'D) It shows that the corpus contains no sentence with the word "rose".',
            ],
            "answer": "A",
            "explanation": (
                'Word2Vec learns from the words around a word. "Prices rose by 3 per cent" '
                'and "Prices fell by 3 per cent" look the same around the verb. So near '
                'means "used in the same way", not "has the same meaning". Do not use these '
                "vectors alone to tell good news from bad news."
            ),
            "learning_outcome": "Interpret nearest neighbours in a word vector space",
        },
        {
            "id": "8.3.2",
            "lesson": "8.3",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student tests the well-known analogy on the vectors from Exercise 3 and "
                'gets a KeyError for "king". What is the best fix?'
            ),
            "code": 'result = vectors["king"] - vectors["man"] + vectors["woman"]',
            "options": [
                "A) Add random vectors for the missing words, so that the code runs.",
                "B) Test an analogy with words that occur in the corpus.",
                "C) Lower the learning rate, so that the model learns rare words.",
                "D) Use a larger window, so that the model sees words outside the corpus.",
            ],
            "answer": "B",
            "explanation": (
                "A Word2Vec model has a vector only for words that occur in its training "
                "text. News about prices and transport has no kings. Random vectors would "
                "make the code run and the result meaningless. For general words, use "
                "vectors that were trained on a very large corpus."
            ),
            "learning_outcome": "Explain what limits the vocabulary of trained word vectors",
        },
        {
            "id": "8.3.3",
            "lesson": "8.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You draw the word vectors with t-SNE. The group with transport words lies "
                "far from the group with school words, and the group with price words lies "
                "in between. What may you conclude?"
            ),
            "options": [
                "A) Price words are twice as close to transport as school words are.",
                "B) Words within a group are similar. More is not certain.",
                "C) The horizontal axis shows the frequency of a word.",
                "D) The three groups would look exactly the same with any seed.",
            ],
            "answer": "B",
            "explanation": (
                "t-SNE tries to keep near neighbours near. It does not keep large "
                "distances, and the axes have no meaning. Another seed or another "
                "perplexity can place the groups differently. To compare two words, compute "
                "the similarity of their original vectors."
            ),
            "learning_outcome": "Read a t-SNE chart with care",
        },
        # ── Lesson 4: Sequence models ────────────────────────────────────────
        {
            "id": "8.4.1",
            "lesson": "8.4",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 4 you measure how much the first word of a long text still "
                "influences the last state. For a simple RNN the value is about 0.00000008. "
                "What does this mean for training?"
            ),
            "options": [
                "A) The first words are stored safely, because the value no longer changes.",
                "B) The learning rate must be divided by the same number.",
                "C) The network can hardly learn anything that depends on the first words.",
                "D) The network needs shorter words, not a shorter text.",
            ],
            "answer": "C",
            "explanation": (
                "The gradient takes the same way back. If the influence is almost zero, the "
                "error at the end does not change how the network treats the first words. "
                "This is the vanishing gradient problem over time. LSTM cells and attention "
                "were invented to shorten or protect this way."
            ),
            "learning_outcome": "Connect vanishing gradients with long texts",
        },
        {
            "id": "8.4.2",
            "lesson": "8.4",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "In each step, an LSTM multiplies its cell state by the forget gate. "
                "Suppose that the gate is always sigmoid(b). About how much of the state is "
                "left after 100 steps for b = 5, and for b = 1?"
            ),
            "options": [
                "A) About 99% for b = 5, and about 73% for b = 1",
                "B) Almost nothing for both, because 100 steps are too many",
                "C) Everything for both, because an LSTM does not forget",
                "D) About half for b = 5, and almost nothing for b = 1",
            ],
            "answer": "D",
            "explanation": (
                "sigmoid(5) = 0.9933, and 0.9933 to the power of 100 is about 0.51. "
                "sigmoid(1) = 0.731, and to the power of 100 this is about "
                "0.00000000000003. The numbers 99% and 73% hold for one single step. An "
                "LSTM can keep information for a long time, but it must learn to keep the "
                "gate open. A high starting bias helps."
            ),
            "learning_outcome": "Work out how the forget gate keeps or loses information",
        },
        {
            "id": "8.4.3",
            "lesson": "8.4",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "You want to write live captions while a minister is speaking. A teammate "
                "suggests a bidirectional LSTM, because it was better in a test on finished "
                "speeches. What is the problem?"
            ),
            "options": [
                "A) It also reads from the end, which is not there yet.",
                "B) It needs two microphones, one for each direction.",
                "C) It can only read texts of up to 16 words.",
                "D) It gives an output of half the size, so it loses information.",
            ],
            "answer": "A",
            "explanation": (
                "A bidirectional LSTM runs one LSTM from left to right and one from right "
                "to left, and joins their states. With a hidden size of 8 for each, the "
                "output has 16 values. The second direction can start only when the text is "
                "complete. For live use you need a model that looks only at the past, or "
                "you accept a delay."
            ),
            "learning_outcome": "Choose between one-directional and bidirectional models",
        },
        # ── Lesson 5: Attention ──────────────────────────────────────────────
        {
            "id": "8.5.1",
            "lesson": "8.5",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "With d_k = 64, a query gives the raw scores 24, 16 and 8. Softmax turns "
                "them into 0.9997, 0.0003 and 0.0000. If you first divide by the square "
                "root of 64, you get 0.665, 0.245 and 0.090. Why does attention divide?"
            ),
            "options": [
                "A) Without it, the weights do not add up to 1.",
                "B) It makes the attention of every word equal.",
                "C) Without it, almost all weight falls on one word.",
                "D) It turns negative scores into positive ones.",
            ],
            "answer": "C",
            "explanation": (
                "Scores are sums over d_k products, so they grow with d_k. Large scores "
                "push softmax into a corner: one weight near 1 and the others near 0. There "
                "the gradient is almost zero and learning stops. Dividing by the square "
                "root of d_k keeps the scores in a normal range. Softmax weights always add "
                "up to 1, with or without the division."
            ),
            "learning_outcome": "Explain the scaling in scaled dot-product attention",
        },
        {
            "id": "8.5.2",
            "lesson": "8.5",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                'In the attention chart of Exercise 5, head 2 connects "delivery" with '
                '"late". A student writes: "Head 2 has learned to find complaints." Why is '
                "this wrong?"
            ),
            "options": [
                "A) The weights in this exercise are random and were never trained.",
                "B) A head can only connect words that stand side by side.",
                "C) Head 2 finds names, and head 1 finds complaints.",
                "D) Attention charts must be read from the bottom to the top.",
            ],
            "answer": "A",
            "explanation": (
                "The exercise builds the calculation, but it does not train it. With random "
                "weights every pattern is chance, and another seed gives another picture. "
                "In a trained model, heads can take on roles, but you must test such a "
                "claim on many sentences."
            ),
            "learning_outcome": "Avoid reading meaning into an untrained attention chart",
        },
        {
            "id": "8.5.3",
            "lesson": "8.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Self-attention stores one weight for every pair of words. A text has 1,000 "
                "tokens. How many weights does one head store, and what happens if the text "
                "is twice as long?"
            ),
            "options": [
                "A) 1,000 weights, and twice as many for the longer text",
                "B) 1,000,000 weights, and twice as many for the longer text",
                "C) 2,000 weights, and four times as many for the longer text",
                "D) 1,000,000 weights, and four times as many for the longer text",
            ],
            "answer": "D",
            "explanation": (
                "1,000 x 1,000 = 1,000,000, and 2,000 x 2,000 = 4,000,000. The price of "
                "attention is memory that grows with the square of the length. The gain is "
                "a direct way from every word to every other word, while an LSTM needs up "
                "to 1,000 steps for the same distance."
            ),
            "learning_outcome": "Compare the cost of attention and of recurrent networks",
        },
        # ── Lesson 6: Transformer architecture ───────────────────────────────
        {
            "id": "8.6.1",
            "lesson": "8.6",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "You remove the positional encoding from the encoder of Exercise 6. Then "
                "you average the output vectors of all words of a sentence. How do the "
                'results for "MAS fined the bank" and "the bank fined MAS" compare?'
            ),
            "options": [
                "A) They differ, because attention reads the words from left to right.",
                "B) They are the same, because the encoder ignores the order.",
                "C) They differ, because the two sentences do not have the same words.",
                "D) They are both zero, because LayerNorm removes the average.",
            ],
            "answer": "B",
            "explanation": (
                "Attention compares every word with every other word, whatever their places "
                "are. Without positional encoding, each word gets the same output vector in "
                "both sentences, only in another place. The average is then the same. "
                "Positional encoding adds a pattern that depends on the place, so that "
                "order counts."
            ),
            "learning_outcome": "Explain why transformers need positional encoding",
        },
        {
            "id": "8.6.2",
            "lesson": "8.6",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student writes one encoder layer. With one layer it works, but with 12 "
                "layers it does not learn. Compare it with the post-norm layer of Exercise "
                "6. What is missing?"
            ),
            "code": (
                "def encoder_layer(x):\n"
                "    x = layer_norm(attention(x))\n"
                "    x = layer_norm(feed_forward(x))\n"
                "    return x"
            ),
            "options": [
                "A) The input must be added back: x = layer_norm(x + attention(x)).",
                "B) A softmax after each layer_norm, so that the values add up to 1.",
                "C) A second positional encoding in front of every layer.",
                "D) The two steps must be swapped, so that feed_forward comes first.",
            ],
            "answer": "A",
            "explanation": (
                "The added input is called a residual connection. It gives the gradient a "
                "direct way back through all layers, and each layer only has to learn a "
                "change. Without it, a deep stack is hard to train. Exercise 6 has two of "
                "these connections in each layer: one around attention and one around the "
                "feed-forward part."
            ),
            "learning_outcome": "Build an encoder layer with residual connections",
        },
        {
            "id": "8.6.3",
            "lesson": "8.6",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "An encoder layer has d_model = 256 and a feed-forward size of 1,024. "
                "Attention uses four matrices of 256 x 256 (for query, key, value and "
                "output). Leave out the biases. Which part has more weights?"
            ),
            "options": [
                "A) Attention, with 262,144 against 1,024",
                "B) Attention, with 1,048,576 against 524,288",
                "C) The feed-forward part, with 524,288 against 262,144",
                "D) Both have the same number, 262,144",
            ],
            "answer": "C",
            "explanation": (
                "Attention: 4 x 256 x 256 = 262,144. Feed-forward: 256 x 1,024 + 1,024 x "
                "256 = 524,288. So two thirds of the weights of a layer sit in the "
                "feed-forward part. Four such layers have about 3.1 million weights. "
                "Attention gets the attention, but the simple part is larger."
            ),
            "learning_outcome": "Count the weights of a transformer encoder layer",
        },
        # ── Lesson 7: Text classification and decoding ───────────────────────
        {
            "id": "8.7.1",
            "lesson": "8.7",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student computes TF-IDF features for a review classifier. What makes the "
                "test score look better than it should?"
            ),
            "code": (
                "vocab, idf = fit_tfidf(all_reviews)\n"
                "features = transform(all_reviews, vocab, idf)\n"
                "features = features.sample(fraction=1.0, shuffle=True, seed=42)\n"
                "train = features.head(800)\n"
                "test = features.tail(200)"
            ),
            "options": [
                "A) The shuffle uses a fixed seed, so the test rows are always the same.",
                "B) The vocabulary and the IDF weights also use the test reviews.",
                "C) The test set holds 20% of the rows, and it should hold at least 50%.",
                "D) Only 200 words are used, so the model cannot learn rare words.",
            ],
            "answer": "B",
            "explanation": (
                "The test must show how the model does on reviews that nobody has seen. "
                "Here the test reviews helped to choose the words and their weights. This "
                "is called data leakage. The effect is often small, but you cannot know "
                "that in advance. A fixed seed is good, because it makes the result "
                "repeatable."
            ),
            "learning_outcome": "Find data leakage in a text pipeline",
        },
        {
            "id": "8.7.2",
            "lesson": "8.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You want AutoMLEngine to try only naive Bayes and pass "
                'candidate_families=["naive_bayes"]. The result lists '
                "RandomForestClassifier, GradientBoostingClassifier and LogisticRegression. "
                "What is the right conclusion for the SDK version in this course?"
            ),
            "options": [
                "A) Naive Bayes ran first and lost, so it was removed from the list.",
                "B) The three models are part of the naive Bayes family.",
                "C) The setting works only when register_best is also set to True.",
                "D) It always tries these three. Read what really ran.",
            ],
            "answer": "D",
            "explanation": (
                "In this version AutoMLEngine has a fixed list of three classifiers. It "
                "trains all of them, takes the best one and tries other settings for it. "
                "The argument is accepted without a warning. So check the output of a tool, "
                "not only your own settings. To train naive Bayes, name it in ModelSpec and "
                "use TrainingPipeline."
            ),
            "learning_outcome": "Check what an automated search really tried",
        },
        {
            "id": "8.7.3",
            "lesson": "8.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "You train a second version of the review model and want to promote it. The "
                "code below promotes version 1 again. Why?"
            ),
            "code": (
                'versions = await registry.get_model_versions("sg_review_baseline_lr")\n'
                "latest = versions[-1]\n"
                "await registry.promote_model(\n"
                '    name="sg_review_baseline_lr",\n'
                "    version=latest.version,\n"
                '    target_stage="production",\n'
                ")"
            ),
            "options": [
                "A) The registry keeps only one version, and it is always called 1.",
                "B) promote_model ignores the version and always takes the first model.",
                (
                    "C) get_model_versions returns the newest version first, so the right index "
                    "is 0."
                ),
                "D) A new version must be in staging for a day before it is listed.",
            ],
            "answer": "C",
            "explanation": (
                "The list starts with the newest version: [2, 1]. The last entry is "
                "therefore the oldest one. With a single version both ways give the same "
                "result, so the mistake shows only later. Test such code with two versions."
            ),
            "learning_outcome": "Select the newest model version from ModelRegistry",
        },
        {
            "id": "8.7.4",
            "lesson": "8.7",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A language model gives three possible next words the scores 2, 1 and 0. At "
                "temperature 1.0 their probabilities are 0.665, 0.245 and 0.090. At "
                "temperature 0.5 they are 0.867, 0.117 and 0.016. Which setting suits "
                "answers about CPF rules, and why?"
            ),
            "options": [
                "A) The lower one, because answers vary less",
                "B) The higher one, because unlikely words are more often correct",
                "C) The lower one, because it makes the model check its facts",
                "D) Either one, because the order of the words stays the same",
            ],
            "answer": "A",
            "explanation": (
                "Dividing the scores by a temperature below 1 makes the differences larger. "
                "The model then follows its best guess more often. This makes answers "
                "steadier, not truer: if the best guess is wrong, a low temperature repeats "
                "the mistake. For slogans or stories, a higher temperature gives more "
                "variety."
            ),
            "learning_outcome": "Choose a decoding temperature for a task",
        },
        # ── Lesson 8: Capstone ───────────────────────────────────────────────
        {
            "id": "8.8.1",
            "lesson": "8.8",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "A classifier decides from which of two sessions a parliament speech comes. "
                "Both sessions have equally many speeches. On 100 held-back speeches the "
                "accuracy is 0.51. The pipeline ran without an error. What do you report?"
            ),
            "options": [
                "A) The model works, because it is right more often than it is wrong.",
                "B) The model has learned nothing useful.",
                "C) The model needs an ONNX export before its accuracy counts.",
                "D) The model is 1% better than the best possible classifier.",
            ],
            "answer": "B",
            "explanation": (
                "Always compare a score with a simple guess, for example the most common "
                "class. With two equal classes, 0.51 on 100 speeches is what a coin would "
                "give. A pipeline without errors only shows that the parts fit together. "
                "Here the words of a speech may not depend on the session at all."
            ),
            "learning_outcome": "Compare a classifier with a simple guess",
        },
        {
            "id": "8.8.2",
            "lesson": "8.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "The capstone model names the category of a news article with an accuracy "
                "of 0.999. The simple guess reaches 0.17. The articles were made from a "
                "fixed set of phrases for each category. What may you tell the newsroom?"
            ),
            "options": [
                "A) It will sort real articles with an accuracy of 0.999.",
                "B) It is overfitted, because no honest model reaches 0.999.",
                "C) It should be replaced by the simple guess, which is easier to explain.",
                "D) It must first be tested on real articles.",
            ],
            "answer": "D",
            "explanation": (
                "The held-back articles are new, so this is not simple overfitting. But "
                "they come from the same generator, with the same phrases. A test score "
                "only tells you about data of the same kind. Real articles use other words, "
                "and some belong to two categories."
            ),
            "learning_outcome": "State what a high score on synthetic data does and does not show",
        },
        {
            "id": "8.8.3",
            "lesson": "8.8",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "The model is in use, and every night new articles arrive. A student "
                "prepares them with the code below. The predictions are now almost random, "
                "although no error appears. Why?"
            ),
            "code": (
                "vocab, idf = fit_tfidf(new_articles)\n"
                "features = transform(new_articles, vocab, idf)\n"
                "predictions = model.predict(features)"
            ),
            "options": [
                (
                    "A) The new articles are too short for TF-IDF, which needs at least 200 "
                    "words."
                ),
                "B) The model must be promoted again every night, or it uses old weights.",
                "C) The columns now stand for other words than in training.",
                "D) transform must be called twice, once for each half of the day.",
            ],
            "answer": "C",
            "explanation": (
                "The model has learned one weight for each column, and the columns stand "
                "for the training words in a fixed order. A new vocabulary puts other words "
                "into the columns. The number of columns can still be 200, so nothing "
                "fails. Save the vocabulary and the IDF weights together with the model, "
                "and only transform new texts."
            ),
            "learning_outcome": "Reuse the fitted vocabulary when a model is in use",
        },
        {
            "id": "8.8.4",
            "lesson": "8.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You look at the confusion matrix of a news classifier. Of 160 economy "
                'articles, 118 are named correctly, 36 are called "property" and 6 '
                "something else. Nearly all other rows are clean. What is the most useful "
                "next step?"
            ),
            "options": [
                "A) Remove all property articles from the training data.",
                "B) Read the 36 articles and look for shared words.",
                "C) Raise the accuracy by testing on fewer economy articles.",
                "D) Train the same model again with another seed.",
            ],
            "answer": "B",
            "explanation": (
                "The matrix shows where the errors are, and the texts show why. Articles "
                "about the economy often mention housing prices. Perhaps the labels are "
                'unclear, or the features need word pairs such as "interest rate". Removing '
                "a category or changing the test set would only hide the problem."
            ),
            "learning_outcome": "Use a confusion matrix to decide what to do next",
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
