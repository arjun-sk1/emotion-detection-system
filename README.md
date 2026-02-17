# 😊 Emotion Detection System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning-based emotion detection system that classifies text into 6 emotion categories using BERT and BiLSTM architecture. Achieves **66.54% test accuracy** with state-of-the-art NLP techniques.

![Emotion Detection Demo](outputs/visualizations/confusion_matrix.png)

## 🎯 Key Features

- **6 Emotion Categories**: Happiness, Sadness, Love, Anger, Surprise, Neutral
- **Sentiment Analysis**: Automatically classifies as Positive, Negative, or Neutral
- **BERT + BiLSTM Architecture**: Combines contextual embeddings with sequential modeling
- **Interactive Web Interface**: User-friendly Streamlit application
- **Batch Processing**: Analyze multiple texts via CSV upload
- **Real-time Predictions**: Instant emotion detection with confidence scores
- **Comprehensive Visualizations**: Charts, confusion matrix, and performance metrics

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **66.54%** |
| **Training Samples** | 78,460 |
| **Validation Samples** | 11,780 |
| **Test Samples** | 8,407 |
| **Model Parameters** | 113M (47M trainable) |

### Per-Emotion Accuracy

| Emotion | Accuracy | F1-Score |
|---------|----------|----------|
| Surprise | 80.69% ⭐ | 0.81 |
| Happiness | 72.28% 😊 | 0.67 |
| Sadness | 69.17% 😢 | 0.69 |
| Love | - ❤️ | 0.73 |
| Anger | 48.36% 😠 | 0.65 |
| Neutral | 43.40% 😐 | 0.60 |

### Training Results

![Training Curves](outputs/visualizations/training_curves.png)

**Final Training Statistics:**
- Train Accuracy: 86.72%
- Validation Accuracy: 66.61%
- Test Accuracy: 66.54%
- Early Stopping: Epoch 9 (best: Epoch 3)

## 🏗️ Architecture

```
Input Text
    ↓
BERT Tokenizer (bert-base-uncased)
    ↓
BERT Embeddings (6 layers frozen, 6 layers trainable)
    ↓
BiLSTM (256 hidden units, 2 layers)
    ↓
Attention Mechanism
    ↓
Dense Layers (512 → 256 → 128)
    ↓
Output (6 emotions)
```

**Key Components:**
- **BERT Base Uncased**: Pre-trained language model
- **Frozen Layers**: 6/12 BERT layers frozen (66.3M parameters)
- **Trainable Layers**: 6 BERT layers + BiLSTM + Classifier (47M parameters)
- **Dropout**: 0.3 (regularization)
- **Hidden Dimension**: 256 (BiLSTM)
- **Batch Size**: 16
- **Learning Rate**: 1e-5 (BERT), 2e-5 (new layers)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster training)
- 8GB RAM minimum (16GB recommended)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/emotion-detection-system.git
cd emotion-detection-system
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download the trained model** (454 MB)

Due to GitHub's file size limits, download the trained model separately:

📥 [Download model.pth from Google Drive](https://drive.google.com/your-link-here)

Place the downloaded file in:
```
models/saved_models/best_model/model.pth
```

### Running the Application

**Option 1: Streamlit Web Interface** (Recommended)
```bash
streamlit run emotion_detection_app_final_v2.py
```

Then open your browser at `http://localhost:8501`

**Option 2: Command Line Evaluation**
```bash
python quick_eval.py
```

**Option 3: Full Pipeline**
```bash
# Train from scratch (requires data)
python run.py --mode train

# Evaluate existing model
python run.py --mode evaluate

# Run test cases
python run.py --mode test
```

## 💻 Usage Examples

### Single Text Prediction

```python
from src.model.predict import EmotionPredictor

predictor = EmotionPredictor('models/saved_models/best_model')

text = "I'm so happy and excited about this!"
emotion, confidence = predictor.predict(text)

print(f"Emotion: {emotion}")        # Output: happiness
print(f"Confidence: {confidence}")  # Output: 0.85
```

### Batch Prediction

```python
texts = [
    "I love spending time with you",
    "This is terrible!",
    "Wow, I didn't expect that!",
]

results = predictor.predict_batch(texts)
for text, emotion, conf in results:
    print(f"{text} → {emotion} ({conf:.2%})")
```

### Web Interface Features

1. **Single Prediction**
   - Enter text manually
   - Get emotion + confidence + sentiment
   - View probability distribution chart
   - Try example sentences

2. **Batch Processing**
   - Upload CSV file with 'text' column
   - Process multiple texts at once
   - View emotion distribution charts
   - Download results as CSV

## 📁 Project Structure

```
emotion_detection_Project/
├── src/
│   ├── data_preparation/          # Data collection and augmentation
│   ├── model/                      # Model architecture and training
│   └── utils/                      # Helper functions
├── models/
│   └── tokenizer/                  # BERT tokenizer files
├── outputs/
│   ├── metrics/                    # Evaluation results
│   └── visualizations/             # Charts and plots
├── emotion_detection_app_final.py  # Main Streamlit app
├── quick_eval.py                   # Quick evaluation script
├── run.py                          # Training/evaluation pipeline
├── config.yaml                     # Configuration file
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

## 🔬 Methodology

### Data Collection
- **Primary Datasets**: GoEmotions, DAIR-Emotion, ISEAR
- **Total Samples**: 78,460 training samples
- **Augmentation**: 2x light augmentation (paraphrasing, synonym replacement)
- **Class Balance**: 10,000 samples per emotion category

### Training Strategy
- **Optimizer**: AdamW with differential learning rates
- **Scheduler**: Linear warmup (10%) + decay
- **Regularization**: 
  - Layer freezing (6/12 BERT layers)
  - Dropout (0.3)
  - Gradient clipping (max_norm=1.0)
  - Early stopping (patience=5)
- **Loss Function**: Cross-entropy with class weights
- **Training Time**: ~4.8 hours on NVIDIA GPU

### Evaluation
- **Metrics**: Accuracy, Precision, Recall, F1-Score
- **Validation**: 15% held-out validation set
- **Testing**: 15% held-out test set
- **Cross-validation**: Stratified split to maintain class distribution

## 📈 Results Analysis

### Strengths
- ✅ **High accuracy on Surprise** (80.69%) - Model excels at detecting unexpected events
- ✅ **Good generalization** - Test accuracy (66.54%) close to validation (66.61%)
- ✅ **Balanced performance** - Consistent across most emotions
- ✅ **Fast inference** - ~100ms per prediction

### Limitations
- ⚠️ **Sarcasm detection** - Challenging (~50% accuracy) due to lack of tone information
- ⚠️ **Mixed emotions** - Model selects dominant emotion
- ⚠️ **Short texts** - Less reliable for very short inputs (< 3 words)
- ⚠️ **Context dependency** - May miss subtle contextual cues

### Comparison with Baselines

| Model | Accuracy | Parameters |
|-------|----------|------------|
| Random Baseline | 16.7% | - |
| Naive Bayes | ~45% | - |
| BERT (fine-tuned) | 58.24% | 110M |
| BERT + Attention | 55.66% | 110M |
| **BERT + BiLSTM** (Ours) | **66.54%** | **113M** |
| BERT + BiLSTM + Multi-data (Prev) | 66.97% | 113M |

## 🛠️ Tech Stack

- **Deep Learning**: PyTorch 2.0+
- **NLP**: Transformers (Hugging Face), BERT
- **Web Framework**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Metrics**: scikit-learn

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Your Name**
- Email: your.email@example.com
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- GitHub: [@yourusername](https://github.com/yourusername)

**Academic Project**
- Institution: [Your College Name]
- Course: BCA (Bachelor of Computer Applications)
- Year: 2024-2025
- Guide: [Guide Name]

## 🙏 Acknowledgments

- **Datasets**: GoEmotions (Google), DAIR-Emotion, ISEAR
- **Pre-trained Model**: BERT (Google AI)
- **Framework**: Hugging Face Transformers
- **Inspiration**: State-of-the-art emotion detection research

## 📚 References

1. Devlin, J., et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
2. Demszky, D., et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions
3. Saravia, E., et al. (2018). CARER: Contextualized Affect Representations for Emotion Recognition

## 📧 Contact

For questions or feedback, please open an issue or contact: your.arjunsk205@gmail.com.com

---

**⭐ If you find this project useful, please consider giving it a star!**

Made with ❤️ for emotion understanding