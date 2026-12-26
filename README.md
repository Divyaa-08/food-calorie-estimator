# Food Recognition and Calorie Estimation

A prototype web app that recognizes 10 foods from a photo and estimates calories
from the portion size chosen by the user.

## Foods
Chicken curry, chicken wings, fried rice, grilled salmon, hamburger, ice cream,
pizza, ramen, steak, sushi.

## Model
- EfficientNetB0 transfer learning (TensorFlow/Keras)
- Subset of Food-101 (ETH Zurich)
- Test accuracy 85.6%, top-3 accuracy 97.2% on 2,500 images

## Run
    pip install -r requirements.txt
    streamlit run app.py

Training code: `train_small.py` (run in Google Colab with a GPU).

## Limitations
- One food per photo; unknown foods are still labelled as one of the 10
- Portion weight is not measured from the photo
- Calories are estimates, not medical advice