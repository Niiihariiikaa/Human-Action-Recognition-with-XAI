# Human Action Recognition with Explainable AI

## Overview
This project presents an advanced deep learning framework for video-based Human Action Recognition (HAR) combined with Explainable AI (XAI) techniques to improve model interpretability and trustworthiness. The system evaluates multiple CNN-RNN and transfer learning architectures, integrates attention mechanisms, and uses a Particle Swarm Optimization (PSO) based weighted ensemble to achieve highly accurate action recognition on the UCF-11 YouTube Action Dataset.

The framework is designed not only to classify human actions from videos but also to explain why a prediction was made using Grad-CAM visualizations, temporal attribution, and skeleton-based joint attention analysis.

---

## Features
- Video-based Human Action Recognition using deep learning
- CNN + GRU and CNN + RNN architectures for spatio-temporal learning
- Transfer learning using VGG16, VGG19, and DenseNet-121
- Self-attention enhanced HAR model
- PSO-optimized weighted ensemble achieving 94% accuracy
- Optimizer benchmarking using Adam, RMSProp, SGD, and Adagrad
- Class imbalance handling using oversampling and weighted loss
- Explainable AI using Grad-CAM and pose-based attention mapping
- Skeleton-level biomechanical interpretation using MediaPipe Pose

---

## Dataset
The project uses the UCF-11 YouTube Action Dataset containing:
- 1,596 video clips
- 11 action categories
- 20 uniformly sampled frames per video
- Input resolution of 64 × 64

### Action Classes
- Basketball Shooting
- Biking
- Diving
- Golf Swing
- Horse Riding
- Soccer Juggling
- Swing
- Tennis Swing
- Trampoline Jumping
- Volleyball Spiking
- Walking

---

## Model Architectures
The framework compares multiple architectures under a common experimental setup:

1. CNN + GRU Baseline  
2. CNN + SimpleRNN  
3. VGG16 + GRU  
4. VGG19 + GRU  
5. DenseNet-121 + GRU  
6. VGG16 + Self-Attention + GRU  
7. PSO Weighted Ensemble  

The PSO ensemble combines predictions from multiple architectures using Particle Swarm Optimization to learn optimal ensemble weights automatically.

---


<img width="1312" height="464" alt="image" src="https://github.com/user-attachments/assets/0a8f06ff-e913-4260-815f-c0b7c7ddf917" />
<img width="991" height="406" alt="image" src="https://github.com/user-attachments/assets/0235c4ae-cc2b-4d60-bfd8-bd38a7d861c9" />


## Results

| Model | Accuracy |
|-------|----------|
| CNN + GRU | 85.3% |
| CNN + SimpleRNN | 75.0% |
| VGG16 + GRU | 79.4% |
| VGG19 + GRU | 75.3% |
| DenseNet-121 + GRU | 80.0% |
| VGG16 + Self-Attention + GRU | 85.3% |
| PSO Ensemble | 94% |

The PSO ensemble significantly outperformed all individual architectures by leveraging complementary strengths from different models.

---

## Explainable AI (XAI)

### Grad-CAM
Generates spatial saliency maps highlighting the regions responsible for predictions.

### Temporal Attribution
Analyzes important frames contributing to action recognition decisions.

### Skeleton-Based Joint Attention
Uses MediaPipe Pose to identify body joints most responsible for each action.

Examples:
- Golf swing emphasizes wrists and elbows
- Diving emphasizes shoulder movement
- Basketball shooting highlights arm extension and ball position

  <img width="983" height="537" alt="image" src="https://github.com/user-attachments/assets/a141785d-b8ec-408c-88a6-b9c4b0296d2a" />
  <img width="873" height="415" alt="image" src="https://github.com/user-attachments/assets/bd78bc58-7e5a-4476-9853-01e883aa5a73" />



---

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- scikit-learn
- Matplotlib
- SHAP
- MediaPipe Pose

---

## Training Details
- 80/20 stratified train-test split
- Oversampling for minority classes
- Weighted categorical cross-entropy loss
- Early stopping and learning rate scheduling
- Batch size: 8
- Input shape: `(20, 64, 64, 3)`

---

## Future Improvements
- Real-time video inference support
- Evaluation on larger datasets such as UCF-101 and Kinetics-400
- Higher input resolution for improved spatial understanding
- Edge-device deployment using model compression
- Counterfactual explainability techniques

---

## Conclusion
This project demonstrates how deep learning, ensemble optimization, and Explainable AI can be combined to create a highly accurate and interpretable Human Action Recognition system. The PSO-based weighted ensemble achieved state-of-the-art performance on the UCF-11 dataset while maintaining transparency through visual and skeletal explanations.
