# Multi-Modal House Price Prediction

A machine learning project that predicts house prices in Southern California using a multi-modal deep learning approach combining CNN (images), MLP (tabular features), and Text CNN (street addresses).

## 🏠 Overview

This project uses a sophisticated multi-modal neural network to predict house prices by analyzing:
- **House images** using Convolutional Neural Networks (CNN)
- **Tabular features** (bedrooms, bathrooms, square feet) using Multi-Layer Perceptron (MLP)
- **Street addresses** using Text Convolutional Neural Networks

The model combines these three data sources to provide accurate house price predictions with an R² score of **0.9553**.

## ✨ Key Features & Improvements

- **Fixed image loading errors** with robust error handling
- **Feature scaling** for better model performance
- **Enhanced model architecture** with modern techniques:
  - Batch normalization
  - Dropout layers
  - Residual connections
  - Global average pooling
- **Comprehensive evaluation** with multiple metrics and visualizations
- **Better data validation** and preprocessing

## 📊 Dataset

The project uses the [House Prices and Images SoCal](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal) dataset from Kaggle, containing:
- **15,474 house records**
- House images (64x64 RGB)
- Property details (beds, baths, sqft, price)
- Location data (street addresses, cities)

### Data Features:
- `image_id`: Unique identifier for each house
- `street`: Street address
- `citi`: City name
- `n_citi`: Numeric city code
- `bed`: Number of bedrooms
- `bath`: Number of bathrooms
- `sqft`: Square footage
- `price`: House price (target variable)

## 🏗️ Model Architecture

### Multi-Modal Design
1. **CNN Branch**: Processes house images
   - 3 Convolutional blocks with BatchNorm and ReLU
   - Global Average Pooling
   - Dense layers with dropout

2. **MLP Branch**: Processes tabular features
   - Feature engineering (price per sqft, bath/bed ratio, total rooms)
   - Residual connections
   - Batch normalization and dropout

3. **Text CNN Branch**: Processes street addresses
   - Text tokenization and embedding
   - 1D Convolution with Global Max Pooling

4. **Fusion Layer**: Combines all branches
   - Concatenation of features
   - Additional dense layers with residual connections
   - Final price prediction

## 📈 Performance Metrics

- **R² Score**: 0.9553
- **Root Mean Squared Error**: $81,164
- **Mean Absolute Error**: $36,697
- **Mean Absolute Percentage Error**: 5.33%
- **Predictions within 10%**: 87.2%
- **Predictions within 20%**: 97.7%

## 🚀 Requirements

```
numpy>=1.21.0
pandas>=1.3.0
tensorflow>=2.8.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
opencv-python>=4.5.0
Pillow>=8.0.0
kagglehub>=0.1.0
```

## 🔧 Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/niccolasparra/HousePredictionML.git
cd HousePredictionML
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up Kaggle API
- Install kaggle: `pip install kaggle`
- Set up your Kaggle API credentials

### 4. Run the notebook
```bash
jupyter notebook HousePredictionML.ipynb
```

## 📝 Code Structure

The notebook is organized into the following sections:

1. **Data Loading & Exploration**
   - Download dataset from Kaggle
   - Exploratory data analysis
   - Data validation

2. **Image Processing**
   - Robust image loading with error handling
   - Image resizing and normalization
   - Data alignment

3. **Feature Engineering**
   - Text preprocessing for street addresses
   - Tabular feature engineering
   - Feature scaling

4. **Model Architecture**
   - Individual model components (CNN, MLP, Text CNN)
   - Multi-modal fusion
   - Modern deep learning techniques

5. **Training & Evaluation**
   - Model compilation and training
   - Comprehensive evaluation metrics
   - Visualizations and analysis

## 🎯 Key Improvements Made

- **Error Handling**: Robust image loading prevents crashes
- **Feature Scaling**: Standardization improves model performance
- **Architecture Enhancements**: 
  - Batch normalization for stable training
  - Dropout for regularization
  - Residual connections for better gradient flow
  - Global average pooling to reduce overfitting
- **Comprehensive Metrics**: Multiple evaluation metrics and visualizations
- **Data Validation**: Better preprocessing and alignment

## 📊 Visualizations

The project includes comprehensive visualizations:
- Training loss curves
- Actual vs Predicted scatter plots
- Residuals analysis
- Error distribution histograms
- Model performance statistics

## 🎮 Future Improvements

- Add more external features (neighborhood data, market trends)
- Implement ensemble methods
- Add model interpretability features
- Optimize for real-time predictions
- Add web interface for interactive predictions

## 📚 Technical Details

- **Framework**: TensorFlow/Keras
- **Image Processing**: OpenCV, PIL
- **Data Processing**: NumPy, Pandas
- **Evaluation**: Scikit-learn
- **Visualization**: Matplotlib

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**Niccolas Parra**
- GitHub: [@niccolasparra](https://github.com/niccolasparra)

---

*This project demonstrates advanced machine learning techniques for real estate price prediction using multi-modal deep learning.*
