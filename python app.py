#!/usr/bin/env python
# coding: utf-8

# In[1]:


from flask import Flask, request, render_template
import numpy as np
import tensorflow as tf
from cv2 import imread,cvtColor,resize
#from keras.models import load_model

app = Flask(__name__)

# Load your trained model (update the model path accordingly)
model = tf.keras.models.load_model('anemia_detection_cnn.h5')  # Replace with your model file path

# Function to preprocess the image
def preprocess_image(image_path):
    image = imread(image_path)
    image = cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    image = resize(image, (64, 64))  # Resize to match the model's input shape
    image = image.astype('float32') / 255.0  # Normalize
    return np.expand_dims(image, axis=0)  # Add batch dimension

@app.route('/', methods=['GET', 'POST'])
def upload_image():
    if request.method == 'POST':
        # Get the uploaded file
        uploaded_file = request.files['file']
        if uploaded_file.filename != '':
            # Save the uploaded file temporarily
            file_path = 'uploads/' + uploaded_file.filename
            uploaded_file.save(file_path)

            # Preprocess the image and make predictions
            processed_image = preprocess_image(file_path)
            prediction = model.predict(processed_image)
            label = 'Anemic' if prediction[0][0] >= 0.5 else 'Non-Anemic'  # Adjust based on model output

            return render_template('index.html', label=label)

    return render_template('index.html', label=None)

if __name__ == '__main__':
    app.run(debug=True)

