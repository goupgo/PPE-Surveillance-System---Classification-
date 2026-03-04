# **🛡️ PPE Multi-Task Monitoring System**

A high-precision Personal Protective Equipment (PPE) monitoring system using a **Two-stage Pipeline**: **YOLOv9** for robust person detection and **EfficientNetV2-M** for fine-grained multi-attribute classification.

## **💡 The Core Concept: 4-Head Attribute Learning**

Unlike traditional "Flat Classification" models that treat every combination (e.g., "White Helmet \+ Blue Vest") as a single label, this project implements a **Multi-head Attribute Learning** architecture. All attributes share a single powerful backbone, branching into four specialized heads:

1. **Coat Type Head**: Classifies the category of clothing (None, PPE Vest).  
2. **Coat Color Head**: Identifies distinct vest colors.  
3. **Helmet Type Head**: Classifies headwear category (No Helmet - Bare head, PPE Helmet, Other Hat).  
4. **Helmet Color Head**: Identifies distinct helmet colors.

### **🚀 Why this approach is superior:**

* **Scalability (Solving Label Explosion)**: In a flat system, adding one new color requires defining dozens of new combined labels. Here, the model learns "base concepts," making it easy to scale without increasing complexity.  
* **Gradient Optimization (Loss Weighting)**: Critical safety errors (e.g., missing a helmet) are penalized more heavily by assigning higher loss weights (e.g., ![][image1]) to Type heads, ensuring the model prioritizes safety over color accuracy.  
* **Intelligent Head Masking**: Implements a masking logic during training where color loss is only calculated when the Type prediction is PPE. This prevents the model from wasting capacity on the colors of civilian clothing.  
* **Small Object Precision**: PPE items like helmets are often very small in wide-angle CCTV frames. By detecting the person first (YOLO) and then cropping/resizing the area for the classifier (EfficientNet), we achieve much higher detail than end-to-end models.

## **📊 Dataset Structure (CSV)**

The dataset uses an attribute-based format, which is ideal for handling **Data Imbalance** through techniques like WeightedRandomSampler.

| filename | c\_type | c\_color | h\_type | h\_color |
| :---- | :---- | :---- | :---- | :---- |
| person\_0001.jpg | 1 (PPE) | 5 (White) | 1 (PPE) | 2 (Yellow) |
| person\_0002.jpg | 0 (None) | 0 (None) | 2 (Other) | 0 (None) |

**Attribute Definitions:**

* **Type Classes**: 0: Not PPE, 1: PPE, 2: Other Hat (Helmet head only).  
* **Color Classes**: 12 defined colors (Orange, Yellow, Green, Blue, White, Red, Grey, Black, Brown, Pink, Purple, None).
* **BUT YOU CAN CHANGE IN CONFIG.PY**

## **🛠️ Technical Stack & Implementation**

* **Backbone**: EfficientNetV2-M (Loaded via timm).  
* **Object Detection**: YOLOv9 (Input size: 1280px).  
* **Training Techniques**:  
  * **EMA (Exponential Moving Average)**: Used to stabilize weights and reduce "flicker" on video inference.  
  * **Focal Loss**: Applied to color heads to handle rare classes.  
  * **Discriminative Learning Rates**: Lower LR for the pre-trained backbone and higher LR for the custom heads.  
* **Deployment**: Exportable to **ONNX** and **TensorRT** for real-time C++ performance.

## **📈 Expected Performance**

* **Accuracy**: \~86.5% \- 91% (Configurable based on Loss Weighting).  
* **F1-Helmet**: 0.95 (High reliability for safety-critical detection).  
* **Inference Speed**: \~25-30 FPS on modern GPUs when optimized via ONNX/C++.
* **Efficiency**: Training requires **\~15-~17GB VRAM** with batch size of 32, recommend batch size of 16 if using **\~15GB VRAM**

## **🏗️ Getting Started**

### **Installation**

pip install torch torchvision timm opencv-python pandas tqdm

### **Usage**

1. **Training**: Run python benchmark.py \--mode 4 to start the 4-head training process.  
2. **Inference**: Use python infer\_test.py to run detection and classification on your video source.

*Note: This project was developed using a proprietary industrial dataset. Weights and sample images are provided for architectural demonstration only.*

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAXCAYAAAB50g0VAAACcUlEQVR4Xu2VO2hUQRSGZ0kENaKgrIv7mrsPBQsxcEVRIlgJFoIIgmAjgtgpGlQMKlgHBDuJlUggRQrBJEQUa7EQbAVRg4/OQohgIfE73JnN5OywuCuCxf3hZ3bOY+afM2fuGpMjx38Ca+0OeAtOJUlyp1qttnVMDMTtqdfrp1qt1namhWKxuKlWqx1mnTM6dmA0Go39LPhMFub3Xn7PwxU4jrug40NwmNMutkMEL2Ef1bEDgQpsYMHHLHyO6ZDYKpXKNjZ4hW0ZX6pS1gD/ceLeOb5kfqndbm/WcQPDZlf7EX6X6gX2CVeRK2G8hgiE17U9ggKHTmRU9g6kMKVSaWSNMU3TdeTdY5OnItbbZVN3XT0370PgsByavS6biEh8u+E8RbLaF4MsNgt/seAR7QwhAol5yLjorvk9v88b1y4hpBj4J+FVE4jsV5w0/gESluGULKr9IVwPvqCXt8pcXj/zT9ivmUiltMi+xTWbzS0kPIePuvohAg6zXhiYZNNpEQkbgb2DQOSDvsRJIie/T9Jded3a/6eQK7fZAzumfR580vbh/wJvmkilu+DFsfgN4/pHys/pjqrQDqj2LmI+wyfhgbxAuf4w3gP/qDxKcnYy3raqJ2OQaxnXL4z5Bewn/Vyun5OXfQyLpzbr1VCgv+LoN9SL89fqCtNTZIGkswT8sFlzL3ky/8Y4JkHyjWL+Bv6EB8Xm+nWa/MQvJr9t9pq7HpiIwz6ne66nSLv6oV6J8CuJTYmT/1jmC2zyNtzA9dJrOEHsRcYPjDMifnUXY8rl8kZ8k1pcgCGXf0g7/hry2qVXEX/CVTN6VTly5PgH+A2sK6zBy2B//QAAAABJRU5ErkJggg==>
