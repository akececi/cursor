import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os
import shutil
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Define paths
model_path = 'C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\\cnn_kidney_01_191224.h5'
test_data_path = 'C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\\TEST_DATA'
confusion_matrix_path = 'C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\\'

# Define image dimensions and number of classes
img_height, img_width = 512, 512

# Load the entire model from the checkpoint file
model = tf.keras.models.load_model(model_path)

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(512, 512))  # Adjust target_size based on your model's input size
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

true_n = 0
false_n = 0

# Initialize lists to collect true and predicted labels
true_labels = []
predicted_labels = []

# Predict and copy images to corresponding class folders
for root, dirs, files in os.walk(test_data_path):
    for file in files:
        if file.lower().endswith(('.bmp', '.gif', '.jpeg', '.jpg', '.png')):
            image_path = os.path.join(root, file)
            image_class = image_path.split("\\")
            true_labels.append(image_class[9])
            img_array = preprocess_image(image_path)
            prediction = model.predict(img_array)
            predicted_class = np.argmax(prediction, axis=1)            
            print(predicted_class[0], image_class[9])
            #exit(0)
            predicted_labels.append(str(predicted_class[0]))
            if predicted_class[0] == int(image_class[9]):
                true_n += 1
                #print(true_n)
            else:
                false_n +=1

       
print("true_n: ", true_n)
print("false_n: ", false_n)

# Calculate metrics
accuracy = accuracy_score(true_labels, predicted_labels)
mae = np.mean(np.abs(np.array(true_labels, dtype=int) - np.array(predicted_labels, dtype=int)))  # Mean Absolute Error
cm = confusion_matrix(true_labels, predicted_labels)

# Sensitivity (Recall) and Specificity
# Sensitivity (Recall) and Specificity
sensitivity = np.mean([
    cm[i, i] / sum(cm[i]) if sum(cm[i]) != 0 else 0  # True Positive Rate per class
    for i in range(len(cm))
])
# Specificity Calculation
specificity_values = []
for i in range(len(cm)):
    tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
    fp = np.sum(cm[:, i]) - cm[i, i]
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificity_values.append(specificity)
specificity = np.mean(specificity_values)


# Print Metrics
print("Accuracy: {:.4f}".format(accuracy))
print("Mean Absolute Error (MAE): {:.4f}".format(mae))
print("Sensitivity (Recall): {:.4f}".format(sensitivity))
print("Specificity: {:.4f}".format(specificity))

# Calculate and save the confusion matrix
cm = confusion_matrix(true_labels, predicted_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
confusion_matrix_path += 'ConfusionMatrix_201224_with_metrics.png'
plt.savefig(confusion_matrix_path)
plt.close()
print(f'Confusion matrix saved at {confusion_matrix_path}')