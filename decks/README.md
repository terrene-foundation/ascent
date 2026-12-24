# Presentation Decks

One slide deck for each of the 10 modules, 1,358 slides in total, made with Reveal.js 5.1.0. See `workspaces/decks/briefs/deck-brief.md` for design specifications.

## Local Preview

```bash
cd decks
python -m http.server 8080
# Open http://localhost:8080/ascent01/deck.html
```

## PDF Export

Each module folder already has a `deck.pdf`. To make a new one:

Append `?print-pdf` to any deck URL, then print to PDF from Chrome.

## Structure

| Module | Title                                       | Slides    |
| ------ | ------------------------------------------- | --------- |
| 1      | Foundations: Statistics, Probability & Data | 87        |
| 2      | Feature Engineering & Experiment Design     | 131       |
| 3      | Supervised ML: Theory to Production         | 165       |
| 4      | Unsupervised ML, Anomaly Detection & NLP    | 147       |
| 5      | LLMs, AI Agents & RAG Systems               | 146       |
| 6      | Alignment, Governance, RL & Production      | 131       |
| 7      | Deep Learning                               | 105       |
| 8      | NLP & Transformers                          | 163       |
| 9      | Fine-Tuning, Alignment & RL                 | 148       |
| 10     | AI Governance, Safety & Enterprise          | 135       |
|        | **Total**                                   | **1,358** |

```
decks/
├── assets/css/theme.css     # Shared Reveal.js theme
├── ascent01/
│   ├── deck.html            # Module 1 slides
│   ├── deck.pdf             # The same slides as a PDF
│   └── speaker-notes.md     # Time and talking points for each slide
├── ...
└── ascent10/                # Module 10, with the same three files
```
