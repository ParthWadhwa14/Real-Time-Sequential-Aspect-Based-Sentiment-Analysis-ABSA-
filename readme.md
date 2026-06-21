```markdown
# 🧠 Autonomous Aspect-Based Sentiment Analysis (ABSA) Engine

An enterprise-grade, end-to-end Machine Learning pipeline that moves beyond basic binary sentiment analysis. This engine autonomously reads unstructured customer reviews, extracts the specific product features being discussed (Aspects), and scores the sentiment for each individual feature using a custom-built Attention-BiLSTM neural network.

Designed for product strategy and management consulting applications, this tool allows businesses to pinpoint exact operational pain points and feature successes from thousands of messy, real-world reviews.

---

## 💡 The Core Idea & Business Value

Standard sentiment models look at a review like *"The laptop screen is stunning, but the battery life is absolutely terrible"* and output **"Neutral"** because the positive and negative cancel out. This destroys valuable business intelligence.

This ABSA engine solves that problem by splitting the text into features. It outputs:

- `screen` → **Positive 🟢**
- `battery life` → **Negative 🔴**

By deploying autonomous NLP extraction (`spaCy`) paired with a mathematical attention mechanism, businesses can feed raw text into the system and instantly generate granular, feature-level dashboards.

---

## 🏗️ System Architecture

This project is built entirely from scratch, utilizing a multi-stage architecture that spans Data Engineering, Natural Language Processing, Deep Learning, and Frontend Deployment.

### 1. Autonomous Data ETL Pipeline (Data-Centric AI)
- **Scraping:** Python scripts pulling raw, 1-star product complaints directly from APIs and the Google Play Store.
- **LLM Extraction Agent:** Utilizing Large Language Models (OpenAI GPT / Llama 3 via Groq) to autonomously format unstructured rants into structured `[Sentence]####[[Triplet]]` training data.
- **Adversarial Generation:** Synthetically generating thousands of edge-case sentences (including multi-aspect sentences and neutral facts) to aggressively train the model against false positives.

### 2. The Deep Learning Engine (PyTorch)
- **Text Vectorization:** GloVe (Global Vectors for Word Representation) embeddings map words to dense mathematical space.
- **Deep Sequence Modeling:** A 2-Layer Bidirectional LSTM (BiLSTM) with 256 hidden dimensions processes the sequential context of the sentences.
- **Custom Attention Mechanism:** A scratch-built Attention layer dynamically shifts the network's mathematical "spotlight" to focus only on adjectives and verbs that modify the targeted aspect.

### 3. Inference & UI (Streamlit + spaCy)
A localized web application that uses `spaCy` (`en_core_web_sm`) to automatically extract nouns and product features from user input, seamlessly routing them through the PyTorch tensors for real-time visual scoring.

---

## 📊 The Dataset Matrix

The engine was trained on a highly diverse, rigorously balanced master dataset of **~35,000 rows**.

- **Standard Domains:** Human-annotated SemEval datasets for `Laptops` and `Restaurants`.
- **Scraped Domains:** Live app reviews ensuring the model understands modern internet syntax, typos, and mobile-specific complaints.
- **Synthetic Injections:** Over 10,000 LLM-generated rows specifically engineered to fix class imbalance, drastically increasing the network's ability to recall and flag negative sentiments (complaints).

**Performance Metrics:**
- **Validation Accuracy:** ~90%
- **Negative Sentiment Recall:** 89% (Crucial for identifying business vulnerabilities)

---

## ⚙️ Complete Setup & Installation Guide

Follow these steps to replicate the environment and run the engine locally.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Real-Time-ABSA.git
cd Real-Time-ABSA
```

### 2. Set Up the Virtual Environment
Ensure you are using Python 3.9+.
```bash
python -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install torch pandas numpy scikit-learn streamlit spacy openai groq google-play-scraper
```

### 4. Download NLP Assets
```bash
python -m spacy download en_core_web_sm
```

> **Note:** You will also need to download the `glove.6B.100d.txt` embedding file and place it in the root directory prior to preprocessing.

### 5. Run the Pipeline
To retrain the model from scratch, execute in this exact order:
```bash
# 1. Sweep all raw and synthetic data into a master CSV
python data_pipeline.py

# 2. Build the vocabulary, handle padding, and map GloVe embeddings
python preprocess.py

# 3. Train the Custom Attention-BiLSTM (engages MPS/CUDA if available)
python train.py
```

### 6. Launch the Interactive Web App
Once the artifacts (`absa_model.pth`, `vocab.pkl`, `embedding_matrix.pt`) are saved in the `/artifacts` folder, launch the UI:
```bash
streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## 🚀 Future Roadmap & Scalability

- **Transformer Migration:** Swapping the BiLSTM backbone for a lightweight distilled transformer (e.g., DistilBERT) to capture even deeper bidirectional context while maintaining inference speed.
- **Automated Dashboarding:** Connecting the Streamlit outputs to a persistent database (PostgreSQL) to track product feature sentiment over time in a time-series graph.
- **Live API Integrations:** Directly hooking the LLM extraction agents into live Slack channels or Zendesk ticket streams for real-time customer support triage.

---

**Built with ❤️ for product leaders and consultants who need actionable intelligence from customer voice.**
```

**Ready to use:** Copy the entire content above (from `# 🧠 ...` to the end) and paste it directly into your `README.md` file.  

Replace `https://github.com/yourusername/Real-Time-ABSA.git` with your actual repository URL before pushing.