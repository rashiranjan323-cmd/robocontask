 **Robocon Oracle Symbol Classifier**

This project implements a CNN based oracle symbol classification system developed for the Robocon vision assignment.   
The objective is to design a reliable base level machine learning model that can distinguish oracle symbols from fake symbols   
under limited data conditions.

**Approach Overview**  
A lightweight CNN is trained exclusively on oracle symbols. Instead of directly learning fake symbols, the trained CNN is used as a feature extractor. During inference, cosine similarity is computed between the input image features   
and learned oracle representations, and a confidence threshold is applied to classify symbols as Oracle or Fake.

 **Project Structure**

* train.py – Script to train the CNN on oracle symbols    
* infer.py – Script to perform oracle vs fake classification on images    
* export\_onnx.py – Script to export the trained model to ONNX format    
* oracle\_cnn.pth – Trained model weights    
* oracle\_cnn.onnx – Exported ONNX model    
* dataset – Contains oracle training, testing, and fake symbol images  

**Training**  
The CNN is trained only on oracle symbols to ensure it learns oracle-specific visual features rather than memorizing fake patterns. The training process uses cross-entropy loss and the Adam optimizer.

**Inference**  
Inference is performed on static images for reproducibility. Given an input image, the model computes a similarity score with oracle representations and classifies the image as Oracle or Fake based on a predefined threshold.

**ONNX Export**  
The trained CNN model is exported to ONNX format to enable portability and deployment across different inference environments.

**Threshold Note**  
A high similarity threshold is used for static image inference. For video or real time camera input, the threshold can be relaxed to account for lighting variations and noise without modifying the model architecture.

 **Future Work**  
For real world arena deployment, a YOLO model can be integrated to localize symbols in real time, after which the CNN classifier can be applied to the detected regions.

* The complete dataset used for training and evaluation is uploaded here:  
  https://drive.google.com/file/d/1Mz9aHZZYN5e0S2aoYWdoHZlud9\_DXfdE/view?usp=sharing