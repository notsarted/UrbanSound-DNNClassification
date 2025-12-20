# Urban Sound Classification

A comprehensive machine learning project for automatic urban sound classification using the UrbanSound8K dataset. This project implements end-to-end audio classification pipeline with advanced deep learning models, feature extraction techniques, and adversarial robustness analysis.

## Overview

Urban sound classification is crucial for smart city applications, environmental monitoring, and public safety systems. This project develops and evaluates multiple deep learning approaches to classify urban audio clips into 10 distinct sound categories, achieving state-of-the-art performance on the UrbanSound8K benchmark dataset.

## Dataset

**UrbanSound8K** is a comprehensive audio dataset for urban sound research:
- **8,732 labeled sound clips** (≤4 seconds each)
- **10 sound classes**: air_conditioner, car_horn, children_playing, dog_bark, drilling, engine_idling, gun_shot, jackhammer, siren, street_music
- **4,000+ hours of audio** from real urban environments
- **10 cross-validation folds** for robust evaluation
- **Variable sampling rates** (16kHz to 48kHz)

### Class Distribution
- **Fold 1-10**: Stratified 10-fold cross-validation
- **Balanced classes**: ~800 samples per class
- **Real-world recordings**: Captured in urban environments
- **Metadata**: Source location, verification status, quality ratings

## Project Structure

```
9.UrbanSound/
├── Core Analysis/
│   ├── 0.Introduction.ipynb              # Project overview and CRISP-DM methodology
│   ├── 1.DataPreparation.ipynb           # Audio preprocessing and dataset preparation
│   ├── 2.FeatureExtractions.ipynb        # Feature engineering and extraction
│   ├── 3.Models&Analysis.ipynb           # Model training and evaluation
│   ├── 4.Analysis.ipynb                  # Comprehensive results analysis
│   └── 5.DeepFool.ipynb                  # Adversarial robustness analysis
│
├── Documentation/
│   ├── notes.txt                         # Detailed preprocessing methodology
│   ├── Refferences.txt                   # Research papers and citations
│   └── requirements.txt                  # Python dependencies
│
├── Dataset/
│   └── urbansound_dataset/
│       ├── audio/                        # Raw audio files (folds 1-10)
│       ├── metadata/                     # UrbanSound8K.csv annotations
│       ├── datasets/features/            # Extracted audio features
│       └── processed_audio/              # Preprocessed audio files
│
├── Features/
│   └── loudnessfeatures/
│       └── loudnessfeatures.csv          # Loudness-based features
│
├── Adversarial Analysis/
│   └── data_for_deepfool/
│       └── mel_spectograms/              # Mel spectrograms for DeepFool
│           └── fold[1-10]/               # Cross-validation folds
│
├── Models & Results/
│   ├── CNN2D_Torch_fold5_*.pth           # Trained PyTorch models
│   └── results/                          # Model evaluation metrics
│       ├── F1A_*_metrics.json            # Feature ablation study results
│       ├── F1B_*_metrics.json            # Baseline model comparisons
│       ├── F2A_*_metrics.json            # Hyperparameter optimization
│       └── *_ypreds.json                 # Model predictions
│
└── README.md                             # This file
```

## Methodology (CRISP-DM)

### 1. Business Understanding
- **Problem**: Automatic classification of urban sound events
- **Impact**: Smart cities, environmental monitoring, public safety
- **Challenges**: Noisy environments, overlapping sounds, short clips

### 2. Data Understanding
- **Dataset Analysis**: UrbanSound8K exploration and statistics
- **Class Distribution**: Analysis of sound categories and characteristics
- **Quality Assessment**: Audio quality and annotation verification

### 3. Data Preparation
- **Audio Preprocessing**: Resampling, normalization, duration standardization
- **Feature Engineering**: MFCC, mel-spectrograms, chroma features
- **Data Augmentation**: Time stretching, pitch shifting, noise addition

### 4. Modeling
- **Baseline Models**: MLP, CNN, RNN architectures
- **Advanced Models**: Deep CNNs, attention mechanisms, transformers
- **Ensemble Methods**: Model combination and stacking

### 5. Evaluation
- **Metrics**: Accuracy, F1-score, precision, recall per class
- **Cross-validation**: 10-fold stratified evaluation
- **Robustness Testing**: Adversarial attacks (DeepFool)

### 6. Deployment
- **Model Optimization**: Inference speed and memory efficiency
- **Real-time Processing**: Streaming audio classification
- **API Development**: RESTful service for audio classification

## Audio Preprocessing Pipeline

### Signal Processing
1. **Resampling**: Unified 22.05kHz sampling rate
2. **Mono Conversion**: Single-channel audio processing
3. **DC Offset Removal**: Mean subtraction for signal centering
4. **Amplitude Normalization**: Peak normalization to [-1, 1] range
5. **Duration Standardization**: Fixed 4-second clips (truncate/pad)

### Feature Extraction

#### Traditional Features
- **MFCC**: 13-40 mel-frequency cepstral coefficients
- **Chroma Features**: 12-bin chromagram representation
- **Spectral Contrast**: Spectral shape descriptors
- **Tonnetz**: Tonal centroid features
- **Zero Crossing Rate**: Temporal feature extraction

#### Deep Learning Features
- **Mel Spectrograms**: 128x128 time-frequency representations
- **Log-Mel Spectrograms**: Logarithmic compression for better dynamic range
- **MFCC + Δ + ΔΔ**: Static + dynamic coefficients
- **Chroma Energy Normalized**: Energy-normalized chromagram

## Model Architectures

### Baseline Models
- **MLP**: Multi-layer perceptron with feature inputs
- **CNN-2D**: 2D convolutional networks for spectrogram classification
- **BiGRU**: Bidirectional gated recurrent units for temporal modeling

### Advanced Architectures
- **Deep CNN**: Multi-layer convolutional networks with residual connections
- **Attention Models**: Self-attention mechanisms for feature weighting
- **Transformer Models**: Audio spectrogram transformers
- **Ensemble Models**: Model averaging and stacking approaches

### Hyperparameter Optimization
- **Learning Rates**: [0.0001, 0.0003, 0.001, 0.003]
- **Batch Sizes**: [32, 64] for memory/performance trade-off
- **Network Depths**: Architecture complexity analysis
- **Regularization**: Dropout, batch normalization, weight decay

## Adversarial Robustness (DeepFool)

### Adversarial Attacks
- **DeepFool Algorithm**: Minimal perturbation for misclassification
- **Targeted Attacks**: Force specific class predictions
- **Untargeted Attacks**: Any misclassification
- **Transferability**: Cross-model attack success rates

### Robustness Evaluation
- **Perturbation Magnitude**: L2/L∞ norm constraints
- **Success Rates**: Attack success vs. perturbation size
- **Computational Cost**: Attack generation time
- **Defense Strategies**: Adversarial training approaches

## Experimental Results

### Model Performance
- **CNN-2D**: State-of-the-art performance on UrbanSound8K
- **Cross-validation**: Consistent performance across folds
- **Class-wise Analysis**: Per-class accuracy and confusion patterns
- **Computational Efficiency**: Inference time and memory usage

### Feature Ablation
- **MFCC Importance**: Cepstral coefficients vs. spectrograms
- **Temporal Features**: Contribution of dynamic coefficients
- **Spectral Features**: Frequency domain representation analysis

### Hyperparameter Impact
- **Learning Rate Sensitivity**: Optimal learning schedules
- **Batch Size Effects**: Training stability and generalization
- **Architecture Depth**: Model capacity vs. overfitting

## Installation and Setup

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 16GB+ RAM for large model training

### Dependencies
```bash
pip install -r requirements.txt
```

Key packages:
- `librosa==0.11.0`: Audio processing and feature extraction
- `torch==2.9.1`: PyTorch deep learning framework
- `soundata==1.0.1`: Audio dataset management
- `transformers==4.57.1`: Transformer model implementations

### Dataset Setup
1. Download UrbanSound8K from https://urbansounddataset.weebly.com/
2. Extract to `urbansound_dataset/` directory
3. Run preprocessing notebooks in order

### Running Experiments
```bash
# Data preparation
jupyter notebook 1.DataPreparation.ipynb

# Feature extraction
jupyter notebook 2.FeatureExtractions.ipynb

# Model training and evaluation
jupyter notebook 3.Models&Analysis.ipynb

# Results analysis
jupyter notebook 4.Analysis.ipynb

# Adversarial analysis
jupyter notebook 5.DeepFool.ipynb
```

## Usage Examples

### Audio Classification
```python
import librosa
import torch
from model import UrbanSoundClassifier

# Load and preprocess audio
audio, sr = librosa.load('audio_file.wav', sr=22050)
audio = preprocess_audio(audio)

# Load trained model
model = UrbanSoundClassifier()
model.load_state_dict(torch.load('CNN2D_Torch_fold5.pth'))

# Classify
with torch.no_grad():
    prediction = model(audio.unsqueeze(0))
    predicted_class = torch.argmax(prediction).item()

class_names = ['air_conditioner', 'car_horn', 'children_playing', 
               'dog_bark', 'drilling', 'engine_idling', 'gun_shot',
               'jackhammer', 'siren', 'street_music']
print(f"Predicted: {class_names[predicted_class]}")
```

### Feature Extraction
```python
import librosa
import numpy as np

# Extract MFCC features
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

# Extract mel spectrogram
mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

# Combine features
features = np.concatenate([mfcc, mel_spec_db], axis=0)
```

## Performance Metrics

### Classification Results
- **Accuracy**: Overall correct classification rate
- **F1-Score**: Harmonic mean of precision and recall
- **Per-Class Metrics**: Individual class performance analysis
- **Confusion Matrix**: Classification error patterns

### Computational Metrics
- **Training Time**: Model convergence time
- **Inference Speed**: Real-time classification capability
- **Memory Usage**: GPU/CPU resource requirements
- **Model Size**: Storage requirements for deployment

## Research Contributions

### Technical Innovations
- **Comprehensive Feature Analysis**: Systematic comparison of audio features
- **Adversarial Robustness**: First DeepFool analysis on UrbanSound8K
- **Hyperparameter Optimization**: Extensive parameter space exploration
- **Cross-validation Methodology**: Rigorous evaluation protocols

### Practical Applications
- **Smart City Infrastructure**: Urban noise monitoring systems
- **Environmental Monitoring**: Automated sound event detection
- **Public Safety**: Emergency sound recognition
- **Urban Planning**: Acoustic environment assessment

## Future Work

### Model Improvements
- **Transformer Architectures**: Audio spectrogram transformers
- **Self-Supervised Learning**: Contrastive learning approaches
- **Multi-Modal Fusion**: Audio-visual urban scene understanding
- **Temporal Modeling**: Long-range dependency capture

### Dataset Extensions
- **Larger Datasets**: Scaling to millions of audio samples
- **Multi-Label Classification**: Overlapping sound event detection
- **Real-Time Processing**: Streaming audio classification
- **Cross-Domain Adaptation**: Transfer learning to new environments

### Robustness Enhancements
- **Adversarial Training**: Defense against adversarial attacks
- **Domain Adaptation**: Generalization to new acoustic environments
- **Uncertainty Quantification**: Confidence estimation for predictions
- **Explainable AI**: Model decision interpretability

## References

### Key Papers
- **UrbanSound8K Dataset**: Salamon & Bello (2014) - Original dataset paper
- **Deep Learning for Audio**: Hershey et al. (2017) - Audio classification review
- **Adversarial Attacks**: Moosavi-Dezfooli et al. (2016) - DeepFool algorithm
- **CRISP-DM Methodology**: Data mining process model

### Related Work
- **Environmental Sound Classification**: Comprehensive literature review
- **Urban Computing**: Smart city audio applications
- **Adversarial Machine Learning**: Robustness in audio domains

## Team
- **André Amaral** (202305445): Audio preprocessing and feature extraction
- **Gabriel Oliveira** (202306805): Model development and training
- **José Sousa** (202208456): Analysis and adversarial robustness

## License

Academic research project. Please cite appropriately when using this work.

## Acknowledgments

- **UrbanSound8K Dataset**: NYU and TAU research groups
- **PyTorch Community**: Deep learning framework support
- **Librosa Developers**: Audio processing library
- **Research Community**: Open-source audio classification research