import os
import glob
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import cv2
import random
import numpy as np



# Configuration thresholds
BRIGHTNESS_DAY_THRESHOLD = 100  
TEMP_WARM_THRESHOLD = 1.2    
TIME_THRESHOLDS = {
    'morning': (100, 140),
    'noon': (140, 180),
    'evening': (60, 100),
}

# Image data directories
image_dir_training = (r"Images\training")
image_dir_test = (r"Images\test")

def load_dataset(image_dir):
    im_list = []
    image_types = ["day", "night"]
    for im_type in image_types:
        for file in glob.glob(os.path.join(image_dir, im_type, "*")):
            im = mpimg.imread(file)
            if not im is None:
                im_list.append((im, im_type))
    return im_list

def standardize_input(image):
    return cv2.resize(image, (1100, 600))

def encode(label):
    return 1 if label == 'day' else 0

def preprocess(image_list):
    standard_list = []
    for item in image_list:
        image = item[0]
        label = item[1]
        standardized_im = standardize_input(image)
        binary_label = encode(label)
        standard_list.append((standardized_im, binary_label))
    return standard_list

def display_image(image, label):
    plt.imshow(image)
    plt.title(str(label))
    plt.axis('off')
    plt.show()

def avg_brightness(rgb_image):
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    sum_brightness = np.sum(hsv[:, :, 2])
    area = 600 * 1100.0
    return sum_brightness / area

def avg_hue(rgb_image):
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    return np.mean(hsv[:, :, 0])

def estimate_time_of_day(rgb_image):
    brightness = avg_brightness(rgb_image)
    warm = check_temp_warmth(rgb_image)

    if 100 <= brightness < 140:
        if warm:
            return 'evening'
        else:
            return 'morning'
        
    elif 140 <= brightness < 180:
        if warm:
            return 'evening'
        else:
            return 'noon'
        
    elif 60 <= brightness < 100:
        if warm:
            return 'evening'
        else:
            return 'night'
    
    else:
        if brightness > 100:
             if warm:
                return 'evening'
             else:
                return 'morning'
        else:
            return 'night'



def estimate_label(rgb_image, threshold=BRIGHTNESS_DAY_THRESHOLD):
    avg = avg_brightness(rgb_image)
    
    if avg > threshold:
        return 1 
    
    return 0 

def check_temp_warmth(rgb_image):
    red_channel = rgb_image[:, :, 0]
    avg_red = np.mean(red_channel)
    
    return avg_red / BRIGHTNESS_DAY_THRESHOLD > TEMP_WARM_THRESHOLD

def get_misclassified_images(test_images, threshold):
    misclassified_images_labels = []
    for image in test_images:
        im = image[0]
        true_label = image[1]
        predicted_label = estimate_label(im)
        if predicted_label != true_label:
            misclassified_images_labels.append((im, predicted_label, true_label))
    return misclassified_images_labels

# Load and preprocess datasets
IMAGE_LIST = load_dataset(image_dir_training)
STANDARDIZED_LIST = preprocess(IMAGE_LIST)

TEST_IMAGE_LIST = load_dataset(image_dir_test)
STANDARDIZED_TEST_LIST = preprocess(TEST_IMAGE_LIST)
random.shuffle(STANDARDIZED_TEST_LIST)

# Display all images
def display_all_images_with_time(test_data, threshold=99):
    for idx, (image, true_label) in enumerate(test_data):
        brightness = avg_brightness(image)
        time_guess = estimate_time_of_day(image)

        if time_guess == "unknown":
            continue

        predicted_label = estimate_label(image)
        label_text = f"True: {'day' if true_label == 1 else 'night'} | Pred: {'day' if predicted_label == 1 else 'night'}"
        time_text = f"Time: {time_guess} | Brightness: {round(brightness, 1)}"
        
        if check_temp_warmth(image):
            time_text += " | Warmth: High"

        print(f"\nImage {idx+1}:")
        print(label_text)
        print(time_text)
        display_image(image, f"{label_text}\n{time_text}")


misclassified_train = get_misclassified_images(STANDARDIZED_LIST, threshold=99)
total_train = len(STANDARDIZED_LIST)
num_correct_train = total_train - len(misclassified_train)
accuracy_train = num_correct_train / total_train

print('Training Accuracy:', accuracy_train)
print('Number of misclassified training images =', len(misclassified_train), 'out of', total_train)

MISCLASSIFIED = get_misclassified_images(STANDARDIZED_TEST_LIST, threshold=99)
total = len(STANDARDIZED_TEST_LIST)
num_correct = total - len(MISCLASSIFIED)
accuracy = num_correct / total

print('\nTesting Accuracy:', accuracy)
print("Number of misclassified images =", len(MISCLASSIFIED), 'out of', total)

display_all_images_with_time(STANDARDIZED_TEST_LIST, threshold=99)

