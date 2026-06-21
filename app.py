import streamlit as st
import torch
import pickle
import warnings
import spacy

warnings.filterwarnings('ignore')

from preprocess import ABSAVocabulary
from model import ABSAClassifier

st.set_page_config(
    page_title="Autonomous ABSA Engine",
    page_icon="🧠",
    layout="centered"
)

# --- LOAD CACHED ARTIFACTS ---
@st.cache_resource
def load_artifacts():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    with open('artifacts/vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
        
    embedding_matrix = torch.load('artifacts/embedding_matrix.pt')
    model = ABSAClassifier(embedding_matrix, hidden_dim=256, dropout_rate=0.5, num_classes=3)
    model.load_state_dict(torch.load('artifacts/absa_model.pth', map_location=device))
    model.to(device)
    model.eval()
    
    # FIXED: Standard spaCy load inside the cached function
    nlp = spacy.load("en_core_web_sm") 
    
    return model, vocab, device, nlp

# --- PREDICTION LOGIC ---
def predict_sentiment(model, vocab, device, text, aspect):
    text_seq = vocab.text_to_sequence(text, max_len=50)
    aspect_seq = vocab.text_to_sequence(aspect, max_len=5)
    
    text_tensor = torch.tensor([text_seq], dtype=torch.long).to(device)
    aspect_tensor = torch.tensor([aspect_seq], dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits = model(text_tensor, aspect_tensor)
        probabilities = torch.nn.functional.softmax(logits, dim=1).squeeze()
        predicted_class_id = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class_id].item() * 100
        
    return predicted_class_id, confidence

def extract_aspects(nlp, text):
    """Uses spaCy to find noun chunks, filtering out basic pronouns."""
    doc = nlp(text)
    # Extract noun phrases (e.g., "the laptop screen", "customer service")
    # We filter out pronouns like "I", "it", "they"
    aspects = [chunk.text.lower() for chunk in doc.noun_chunks if chunk.root.pos_ != "PRON"]
    
    # Remove duplicates
    return list(set(aspects))

# --- UI LAYOUT ---
def main():
    st.title("🧠 Autonomous Insight Engine")
    st.markdown("Paste a customer review below. The engine will automatically detect the features being discussed and score their individual sentiments.")
    
    with st.spinner("Waking up the neural network and NLP engine..."):
        model, vocab, device, nlp = load_artifacts()

    review_text = st.text_area("Customer Review", height=150, placeholder="e.g., The laptop screen is stunning, but the mobile that I purchased is the worst.")
    
    analyze_button = st.button("Extract & Analyze", type="primary")

    if analyze_button:
        if not review_text:
            st.warning("Please enter a review to analyze.")
        else:
            st.markdown("---")
            st.subheader("📊 Extracted Insights")
            
            # Step 1: Autonomous Extraction
            detected_aspects = extract_aspects(nlp, review_text)
            
            if not detected_aspects:
                st.info("No specific product features or nouns detected in this text.")
            else:
                # Step 2: Loop through each detected aspect and pass to the PyTorch model
                cols = st.columns(3) # Create a nice grid layout
                
                for idx, aspect in enumerate(detected_aspects):
                    class_id, confidence = predict_sentiment(model, vocab, device, review_text, aspect)
                    
                    # Display results dynamically in the grid
                    with cols[idx % 3]:
                        if class_id == 1:
                            st.success(f"**{aspect.title()}**\n\n🟢 Positive ({confidence:.0f}%)")
                        elif class_id == 0:
                            st.error(f"**{aspect.title()}**\n\n🔴 Negative ({confidence:.0f}%)")
                        else:
                            st.info(f"**{aspect.title()}**\n\n⚪ Neutral ({confidence:.0f}%)")

if __name__ == "__main__":
    main()