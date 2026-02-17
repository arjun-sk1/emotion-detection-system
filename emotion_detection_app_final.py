import streamlit as st
import torch
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
from transformers import BertTokenizer
import numpy as np
import sys

st.set_page_config(
    page_title="Emotion Detection System",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 25px;
        border-radius: 10px;
        border: 2px solid #444;
        text-align: center;
    }
    .metric-card h3 {
        color: #ffffff;
        margin-bottom: 10px;
    }
    .big-value {
        font-size: 48px;
        font-weight: bold;
        color: #4CAF50;
    }
    .positive { color: #4CAF50 !important; }
    .negative { color: #f44336 !important; }
    .neutral-sent { color: #9e9e9e !important; }
</style>
""", unsafe_allow_html=True)

sys.path.append(str(Path(__file__).parent.parent))

from src.model.model_architecture import EmotionClassifier


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_sentiment(emotion):
    """Map emotion to sentiment"""
    positive = ['happiness', 'joy', 'love', 'surprise']
    negative = ['sadness', 'anger']

    if emotion in positive:
        return 'Positive', '✅', 'positive'
    elif emotion in negative:
        return 'Negative', '❌', 'negative'
    else:
        return 'Neutral', '➖', 'neutral-sent'


def get_emotion_emoji(emotion):
    emoji_map = {
        'happiness': '😊', 'joy': '😊', 'sadness': '😢',
        'love': '❤️', 'anger': '😠', 'surprise': '😮', 'neutral': '😐'
    }
    return emoji_map.get(emotion, '😐')


def get_emotion_color(emotion):
    color_map = {
        'happiness': '#FFD700', 'joy': '#FFD700', 'sadness': '#4169E1',
        'love': '#FF1493', 'anger': '#FF4500', 'surprise': '#9370DB', 'neutral': '#808080'
    }
    return color_map.get(emotion, '#808080')


# ============================================================================
# MODEL LOADING
# ============================================================================

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EmotionClassifier(num_labels=6, dropout=0.3, hidden_dim=256, freeze_layers=6)
    model_path = Path('models/saved_models/best_model/model.pth')

    if not model_path.exists():
        st.error(f"❌ Model not found at: {model_path}")
        st.stop()

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device


@st.cache_resource
def load_tokenizer():
    tokenizer_path = Path('models/tokenizer')
    if tokenizer_path.exists():
        return BertTokenizer.from_pretrained(tokenizer_path)
    return BertTokenizer.from_pretrained('bert-base-uncased')


# ============================================================================
# PREDICTION
# ============================================================================

def predict_emotion(text, model, tokenizer, device):
    """Predict with CORRECT label order"""
    emotion_labels = ['anger', 'joy', 'love', 'neutral', 'sadness', 'surprise']
    display_map = {'joy': 'happiness'}

    encoding = tokenizer.encode_plus(
        text, add_special_tokens=True, max_length=128,
        padding='max_length', truncation=True,
        return_attention_mask=True, return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probs, dim=1)
        all_probs = probs[0].cpu().numpy()

    raw_label = emotion_labels[prediction.item()]
    predicted_emotion = display_map.get(raw_label, raw_label)
    confidence_score = confidence.item()
    chart_labels = [display_map.get(l, l) for l in emotion_labels]

    return predicted_emotion, confidence_score, all_probs, chart_labels


# ============================================================================
# VISUALIZATIONS
# ============================================================================

def create_confidence_chart(probabilities, labels):
    """Fixed sorting - no KeyError"""
    # Create index array for sorting
    sorted_idx = np.argsort(probabilities)[::-1]
    sorted_probs = probabilities[sorted_idx]
    sorted_labels = [labels[i] for i in sorted_idx]
    sorted_colors = [get_emotion_color(labels[i]) for i in sorted_idx]

    fig = go.Figure(data=[
        go.Bar(
            y=sorted_labels, x=sorted_probs, orientation='h',
            marker_color=sorted_colors,
            text=[f'{p:.1%}' for p in sorted_probs],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>%{x:.1%}<extra></extra>'
        )
    ])

    fig.update_layout(
        title='Confidence Scores by Emotion',
        xaxis_title='Confidence', yaxis_title='',
        xaxis_range=[0, max(sorted_probs) * 1.15],
        height=350, showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )

    return fig


def create_emotion_distribution_chart(emotion_counts):
    emotions = list(emotion_counts.keys())
    counts = list(emotion_counts.values())
    colors = [get_emotion_color(e) for e in emotions]

    fig = go.Figure(data=[
        go.Pie(
            labels=[f"{get_emotion_emoji(e)} {e.title()}" for e in emotions],
            values=counts, marker_colors=colors,
            textinfo='label+percent',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>'
        )
    ])

    fig.update_layout(
        title='Emotion Distribution', height=450,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )
    return fig


def create_sentiment_chart(sentiment_counts):
    sentiments = list(sentiment_counts.keys())
    counts = list(sentiment_counts.values())
    colors = {'Positive': '#4CAF50', 'Negative': '#f44336', 'Neutral': '#9e9e9e'}
    bar_colors = [colors.get(s, '#808080') for s in sentiments]

    fig = go.Figure(data=[
        go.Bar(
            x=sentiments, y=counts, marker_color=bar_colors,
            text=counts, textposition='outside',
            hovertemplate='<b>%{x}</b><br>%{y}<extra></extra>'
        )
    ])

    fig.update_layout(
        title='Sentiment Distribution',
        xaxis_title='', yaxis_title='Count',
        height=350, showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )
    return fig


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    st.title("😊 Emotion Detection System")
    st.markdown("**BERT + BiLSTM Model | 66.54% Test Accuracy**")

    try:
        model, device = load_model()
        tokenizer = load_tokenizer()
        st.sidebar.success("✅ Model loaded!")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.stop()

    # Sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Information")
    st.sidebar.markdown("""
    - **Architecture:** BERT + BiLSTM + Attention
    - **Test Accuracy:** 66.54%
    - **Emotions:** 6 categories
    - **Trainable Params:** 47M
    - **Frozen Layers:** 6/12
    """)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 Per-Emotion Accuracy")
    st.sidebar.markdown("""
    - **Surprise:** 80.69% ⭐
    - **Happiness:** 72.28% 😊
    - **Sadness:** 69.17% 😢
    - **Anger:** 48.36% 😠
    - **Neutral:** 43.40% 😐
    """)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚠️ Limitations")
    st.sidebar.markdown("""
    - **Sarcasm:** Difficult to detect (~50% accuracy)
    - **Mixed emotions:** May pick dominant one
    - **Context-dependent:** Best with clear statements
    """)

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📊 Batch Processing", "📖 Guide"])

    # ========================================================================
    # TAB 1
    # ========================================================================

    with tab1:
        st.markdown("### Enter text to analyze:")

        user_text = st.text_area(
            "Text", placeholder="Type or paste your text here...",
            height=100, label_visibility="collapsed"
        )

        col1, col2 = st.columns(2)
        with col1:
            predict_btn = st.button("🎯 Predict Emotion", type="primary", use_container_width=True)
        with col2:
            clear_btn = st.button("🔄 Clear", use_container_width=True)

        if clear_btn:
            st.rerun()

        if predict_btn and user_text.strip():
            with st.spinner("🔍 Analyzing..."):
                emotion, confidence, probs, labels = predict_emotion(
                    user_text.strip(), model, tokenizer, device
                )

            sentiment, sent_icon, sent_class = get_sentiment(emotion)
            emoji = get_emotion_emoji(emotion)

            st.markdown("---")
            st.markdown("### 📈 Results:")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Emotion</h3>
                    <div class='big-value'>{emoji}</div>
                    <div style='font-size: 24px; color: white; margin-top: 10px;'><b>{emotion.upper()}</b></div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Confidence</h3>
                    <div class='big-value' style='color: #2196F3;'>{confidence:.1%}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Sentiment</h3>
                    <div class='big-value {sent_class}'>{sent_icon}</div>
                    <div style='font-size: 24px; margin-top: 10px;' class='{sent_class}'><b>{sentiment.upper()}</b></div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")
            st.plotly_chart(create_confidence_chart(probs, labels), use_container_width=True)

            with st.expander("📊 View Detailed Probabilities"):
                # Fixed: Create DataFrame properly
                prob_data = []
                for i, label in enumerate(labels):
                    prob_data.append({
                        'Emotion': f"{get_emotion_emoji(label)} {label.title()}",
                        'Probability': f'{probs[i]:.2%}',
                        'Value': probs[i]
                    })
                prob_df = pd.DataFrame(prob_data).sort_values('Value', ascending=False).drop('Value', axis=1)
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

        elif predict_btn:
            st.warning("⚠️ Please enter text!")

        st.markdown("---")
        st.markdown("### 💡 Try these examples:")

        examples = {
            "😊 Happy": "I'm so happy and excited about this!",
            "😢 Sad": "I feel so lost and sad today",
            "❤️ Love": "I love you more than anything",
            "😠 Angry": "This is absolutely terrible!",
            "😮 Surprise": "Wow! I can't believe this!",
            "😐 Neutral": "The meeting is at 3pm",
            "🤔 Complex": "I'm happy but also nervous"
        }

        cols = st.columns(4)
        for idx, (label, text) in enumerate(examples.items()):
            with cols[idx % 4]:
                if st.button(label, key=f"ex_{idx}", use_container_width=True):
                    with st.spinner("Analyzing..."):
                        emo, conf, _, _ = predict_emotion(text, model, tokenizer, device)
                    sent, si, _ = get_sentiment(emo)
                    st.success(f"**{text}**\n\n{get_emotion_emoji(emo)} **{emo.upper()}** ({conf:.0%}) | {si} {sent}")

    # ========================================================================
    # TAB 2
    # ========================================================================

    with tab2:
        st.markdown("### Upload CSV file for batch emotion analysis")

        sample_df = pd.DataFrame({
            'text': [
                "I'm so happy!", "This is sad", "I love this",
                "I'm angry", "What a surprise!", "The meeting is at 3pm"
            ]
        })

        st.download_button(
            "📥 Download Sample CSV",
            sample_df.to_csv(index=False),
            "sample.csv", "text/csv"
        )

        uploaded_file = st.file_uploader("Choose CSV", type=['csv'])

        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)

                if 'text' not in df.columns:
                    st.error("❌ CSV must have 'text' column!")
                else:
                    st.success(f"✅ Loaded {len(df)} texts")

                    with st.expander("👀 Preview"):
                        st.dataframe(df.head(10), use_container_width=True)

                    if st.button("🚀 Analyze All", type="primary", use_container_width=True):
                        progress = st.progress(0)
                        status = st.empty()

                        results = []
                        emotion_counts = {}
                        sentiment_counts = {'Positive': 0, 'Negative': 0, 'Neutral': 0}

                        for idx, row in df.iterrows():
                            status.text(f"Processing {idx + 1}/{len(df)}...")

                            text = str(row['text']).strip()
                            emo, conf, _, _ = predict_emotion(text, model, tokenizer, device)
                            sent, si, _ = get_sentiment(emo)

                            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
                            sentiment_counts[sent] += 1

                            results.append({
                                'text': text,
                                'emotion': f"{get_emotion_emoji(emo)} {emo.title()}",
                                'confidence': f'{conf:.1%}',
                                'sentiment': f"{si} {sent}"
                            })

                            progress.progress((idx + 1) / len(df))

                        status.text("✅ Complete!")

                        st.markdown("---")
                        st.markdown("### 📊 Analysis Summary")

                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Texts", len(df))
                        with col2:
                            most = max(emotion_counts, key=emotion_counts.get)
                            st.metric("Most Common", f"{get_emotion_emoji(most)} {most.title()}")
                        with col3:
                            st.metric("Positive", sentiment_counts['Positive'])
                        with col4:
                            st.metric("Negative", sentiment_counts['Negative'])

                        st.markdown("---")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.plotly_chart(
                                create_emotion_distribution_chart(emotion_counts),
                                use_container_width=True
                            )

                        with col2:
                            st.plotly_chart(
                                create_sentiment_chart(sentiment_counts),
                                use_container_width=True
                            )

                        st.markdown("---")
                        st.markdown("### 📝 Detailed Results")

                        results_df = pd.DataFrame(results)
                        st.dataframe(results_df, use_container_width=True, height=400)

                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            "📥 Download Results", csv,
                            "emotion_analysis.csv", "text/csv",
                            use_container_width=True
                        )

            except Exception as e:
                st.error(f"Error: {str(e)}")

    # ========================================================================
    # TAB 3
    # ========================================================================

    with tab3:
        st.markdown("""
        ## 📖 User Guide

        ### How to Use

        #### 🔍 Single Prediction
        1. Enter text
        2. Click Predict
        3. View emotion + sentiment
        4. Check confidence chart

        #### 📊 Batch Processing
        1. Upload CSV with 'text' column
        2. Click Analyze All
        3. View charts
        4. Download results

        ### Emotions & Sentiment

        | Emotion | Emoji | Sentiment |
        |---------|-------|-----------|
        | Happiness | 😊 | Positive ✅ |
        | Sadness | 😢 | Negative ❌ |
        | Love | ❤️ | Positive ✅ |
        | Anger | 😠 | Negative ❌ |
        | Surprise | 😮 | Positive ✅ |
        | Neutral | 😐 | Neutral ➖ |

        ### Performance
        - **Test Accuracy:** 66.54%
        - **Best:** Surprise (80.69%)
        - **Dataset:** 78,460 samples

        ### Known Limitations
        - **Sarcasm:** Hard to detect (~50%)
        - **Mixed emotions:** Picks dominant
        - **Very short texts:** Less reliable

        ### Tips
        ✅ Use complete sentences
        ✅ Provide context
        ✅ Be clear and specific
        ❌ Avoid very short texts
        ❌ Don't mix multiple emotions
        """)


if __name__ == "__main__":
    main()