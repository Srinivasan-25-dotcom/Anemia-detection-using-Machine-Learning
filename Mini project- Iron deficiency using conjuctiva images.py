#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import cv2
import numpy as np
# Load dataset
## Load Images
def load_images(folder_path):
    images = []
    labels = []
    for subfolder in os.listdir(folder_path):
        subfolder_path = os.path.join(folder_path, subfolder)
        if os.path.isdir(subfolder_path):  # Check if it's a directory
            for file_name in os.listdir(subfolder_path):
                if file_name.endswith(('.jpg', '.png', '.jpeg', '.bmp')):  # Check image extensions
                    image_path = os.path.join(subfolder_path, file_name)
                    image = cv2.imread(image_path)
                    images.append(image)
                    labels.append(subfolder)  # Label from subfolder name
    return images, labels


image_dir='C:\\Users\\srihe\\Downloads\\mini project\\CP-AnemiC dataset (1)'
images,labels=load_images(image_dir)


# In[2]:


## Enhance Images
def enhance_images(images):
    enhanced_images = []
    for image in images:
        enhanced_image = cv2.convertScaleAbs(image, alpha=1.5, beta=0)
        enhanced_images.append(enhanced_image)
    return enhanced_images


# In[3]:


enhanced_images = enhance_images(images)


# In[4]:


def segment_images(enhanced_images):
    segmented_images = []
    for enhanced_image in enhanced_images:
        gray_image = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        segmented_images.append(thresh)
    return segmented_images


# In[5]:


segmented_images = segment_images(enhanced_images)


# In[6]:


## Image Augmentation
def augment_image(image, label):
    augmented_images = []
    augmented_labels = []

    # Rotation (±30 degrees)
    for angle in [-30, 0, 30]:
        rotated_image = cv2.warpAffine(image, cv2.getRotationMatrix2D((image.shape[1] // 2, image.shape[0] // 2), angle, 1.0), (image.shape[1], image.shape[0]))
        augmented_images.append(rotated_image)
        augmented_labels.append(label)

    # Translation (±10 pixels)
    for x_translation in [-10, 0, 10]:
        for y_translation in [-10, 0, 10]:
            translated_image = cv2.warpAffine(image, np.float32([[1, 0, x_translation], [0, 1, y_translation]]), (image.shape[1], image.shape[0]))
            augmented_images.append(translated_image)
            augmented_labels.append(label)

    # Flipping (horizontal and vertical)
    for flip_type in [0, 1]:
        flipped_image = cv2.flip(image, flip_type)
        augmented_images.append(flipped_image)
        augmented_labels.append(label)

    return augmented_images, augmented_labels


# In[7]:


augmented_images_list = []
augmented_labels_list = []
for image, label in zip(segmented_images, labels):
    augmented_images, augmented_labels = augment_image(image, label)
    augmented_images_list.extend(augmented_images)
    augmented_labels_list.extend(augmented_labels)


# In[8]:


#Convert to CIELAB
def convert_to_cielab(images):
    cielab_images = []
    for image in images:
        if len(image.shape) == 3:  # Check if image has 3 channels
            cielab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        else:  # Convert grayscale to BGR
            cielab_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cielab_image = cv2.cvtColor(cielab_image, cv2.COLOR_BGR2LAB)
            cielab_images.append(cielab_image)
    return cielab_images


# In[9]:


## Define labels
labels = ['Anemic', 'Non-anemic']

## Convert string labels to integer labels
def convert_labels(labels):
    integer_labels = np.array([labels.index(label) for label in labels])
    return integer_labels


# In[10]:


## Resize Images
def resize_images(images, size=(128, 128)):
    resized_images = []
    for image in images:
        resized_image = cv2.resize(image, size)
        resized_images.append(resized_image)
    return resized_images


# In[11]:


images, labels = load_images(image_dir)
    
# Convert string labels to integer labels
integer_labels = convert_labels(labels)
    
images = resize_images(images)  
enhanced_images = enhance_images(images)
segmented_images_list = segment_images(enhanced_images)

augmented_images_list = []
augmented_labels_list = []
for image, label in zip(segmented_images_list, integer_labels):
    augmented_images, augmented_labels = augment_image(image, label)
    augmented_images_list.extend(augmented_images)
    augmented_labels_list.extend(augmented_labels)

# Convert lists to numpy arrays
augmented_images_array = np.array(augmented_images_list)
augmented_labels_array = np.array(augmented_labels_list)

# Convert to lab
cielab_images_list = convert_to_cielab(augmented_images_array)
cielab_images_array = np.array(cielab_images_list)


# In[12]:


cielab_images_array=np.resize(cielab_images_array,(2750,128,128,3))


# In[61]:


#cielab_images_array=np.resize(cielab_images_array,(2750,256,256,3))


# In[13]:


len(cielab_images_array)


# In[14]:


augmented_labels_array=np.resize(augmented_labels_array,(2750,1))


# In[15]:


augmented_labels_array.shape


# In[15]:


cielab_images_array.shape


# In[16]:


# Split data
import sklearn 
from sklearn import model_selection
X_train, X_test, y_train, y_test = model_selection.train_test_split(cielab_images_array, augmented_labels_array, test_size=0.2, random_state=42)
from tensorflow import keras
from keras import utils
# Convert integer labels to categorical
y_train = utils.to_categorical(y_train)
y_test = utils.to_categorical(y_test)


# In[17]:


X_train.shape


# In[27]:


X_test.shape


# In[18]:


X_train=X_train/255
X_test=X_test/255


# In[19]:


input_shape=(128,128,3)


# In[20]:


#construct cnn
from keras import Sequential
from keras import layers
from keras import optimizers
from keras import activations
from keras import regularizers

## Define CNN Model
model = Sequential()

# Convolutional Layer 1
model.add(layers.Conv2D(96, (11, 11), activation=activations.relu, input_shape=input_shape, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.MaxPooling2D((2, 2), strides=2))
model.add(layers.BatchNormalization())
# Convolutional Layer 2
model.add(layers.Conv2D(128, (5, 5), padding='same', activation=activations.relu, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.MaxPooling2D((2, 2), strides=2))
model.add(layers.BatchNormalization())

# Convolutional Layer 3
model.add(layers.Conv2D(256, (3, 3), padding='same', activation=activations.relu, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.MaxPooling2D((2, 2), strides=2))
model.add(layers.BatchNormalization())

# Convolutional Layer 4
model.add(layers.Conv2D(256, (3, 3), padding='same', activation=activations.relu, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.MaxPooling2D((2, 2), strides=2))
model.add(layers.BatchNormalization())

# Convolutional Layer 5
model.add(layers.Conv2D(4096,(3, 3), padding='same', activation=activations.relu, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.MaxPooling2D((2, 2), strides=2))
model.add(layers.BatchNormalization())
# Fully Connected Layers
model.add(layers.Flatten())
model.add(layers.Dense(4096, activation=activations.relu, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.Dropout(0.3))
model.add(layers.Dense(4096, activation=activations.relu, kernel_regularizer=regularizers.l2(0.001)))
model.add(layers.Dropout(0.3))

# Output Layer
model.add(layers.Dense(1, activation='sigmoid'))

# Compile Model
sgd = optimizers.SGD(learning_rate=0.01, decay=0.001, momentum=0.9)
model.compile(optimizer=sgd, loss='binary_crossentropy', metrics=['accuracy'])
model.summary()


# In[ ]:


model.fit(X_train, y_train, epochs=15, batch_size=128, validation_data=(X_test, y_test))


# In[73]:


model.evaluate(X_test,y_test)


# In[ ]:


y_pred_cnn=model.predict(X_test)


# In[95]:
import tensorflow as tf

# Assuming you have a trained model named 'model'
#model.save("C:\\Users\\srihe\\Downloads\\mini project\\Mini project- Iron deficiency using conjuctiva images.py")


model.save(r'C:\\Users\\srihe\\Downloads\\mini project\\anemia_detection_cnn.h5')
print("Model saved successfully.")




# In[41]:



# In[59]:






# In[63]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[80]:





# In[81]:





# In[82]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[86]:





# In[ ]:





# In[87]:


len(y_test)


# In[88]:


len(y_train)


# In[89]:


from tensorflow import keras


# In[116]:


#Define CNN model architecture
from tensorflow import keras
from keras import optimizers
from keras import models
from keras import layers
#from layers import Conv2D,BatchNormalization,MaxPooling2D,Dense,Flatten,Dropout
def create_cnn_model(input_shape):
    model = models.Sequential()

    model.add(layers.Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(128,128,3)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))
          
    model.add(layers.Conv2D(64,kernel_size=(3,3),padding='valid',activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))
          
    model.add(layers.Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))
          
    model.add(layers.Flatten())
          
    model.add(layers.Dense(5000,activation='relu'))
    model.add(layers.Dropout(0.1))
    model.add(layers.Dense(5000,activation='relu'))
    model.add(layers.Dropout(0.1))
    model.add(layers.Dense(1,activation='sigmoid'))       

    model.summary()


    return model


# In[117]:


# Train the model
def train_model(X_train, X_test, y_train, y_test):
    input_shape = (128, 128, 3)  # Replace with your actual input shape
    #y_train = y_train.reshape(-1, 1)
    #y_test = y_test.reshape(-1, 1)

    model = create_cnn_model(input_shape)
    history = model.fit(X_train, y_train, epochs=15, batch_size=64, validation_data=(X_test, y_test))
    return model, history


# In[118]:


# Evaluate the model
def evaluate_model(model, X_test, y_test):
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {accuracy:.2f}")


# In[119]:


model, history = train_model(X_train, X_test, y_train, y_test)
evaluate_model(model, X_test, y_test)


# In[94]:





# In[95]:


len(y_train)


# In[15]:





# In[ ]:





# In[ ]:





# In[27]:





# In[ ]:







# In[17]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




