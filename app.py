# import base64
# import io
# import json
# import os
# import random

# import numpy as np
# import pandas as pd
# import streamlit as st
# import tensorflow as tf
# from PIL import Image, ImageFilter, ImageOps

# st.set_page_config(page_title="Food Calorie Estimator", page_icon="🍽️", layout="wide")


# @st.cache_resource
# def load_model():
#     with open("class_names.json") as f:
#         names = json.load(f)
#     return tf.keras.models.load_model("food_model.keras"), names


# def pretty(name):
#     return name.replace("_", " ").title()


# QUOTES = [
#     "Every plate tells a story. Know what yours is saying.",
#     "Food is more than numbers. Enjoy it, and understand it.",
#     "Small choices, made daily, become a way of life.",
#     "Eat with curiosity, not with guilt.",
#     "Good food feeds the body. Shared food feeds the heart.",
# ]


# def set_background(image=None):
#     css = "linear-gradient(135deg, #2b1a10, #171614 55%, #10241c)"
#     if image is not None:
#         small = image.copy()
#         small.thumbnail((900, 900))
#         small = small.filter(ImageFilter.GaussianBlur(12))
#         buf = io.BytesIO()
#         small.save(buf, "JPEG")
#         data = base64.b64encode(buf.getvalue()).decode()
#         css = ("linear-gradient(rgba(14,14,14,.82), rgba(14,14,14,.82)), "
#                f"url(data:image/jpeg;base64,{data})")
#     st.markdown(f"""<style>
#     .stApp {{background: {css}; background-size: cover;
#              background-attachment: fixed;}}
#     header[data-testid="stHeader"] {{background: transparent;}}
#     </style>""", unsafe_allow_html=True)


# model, names = load_model()
# table = pd.read_csv("calories.csv").set_index("food_name")
# log = st.session_state.setdefault("log", [])

# with st.sidebar:
#     st.header("Supported foods")
#     st.markdown("\n".join(f"- {pretty(n)}" for n in names))
#     st.info("Calories are estimates. Use one food per photo.")

# st.title("🍽️ Food Calorie Estimator")
# st.write("Upload a food photo, confirm the dish and enter the portion.")
# quote = st.session_state.setdefault("quote", random.choice(QUOTES))
# st.markdown(f"> ✨ *{quote}*")

# left, right = st.columns(2, gap="large")

# with left:
#     st.subheader("1. Upload a photo")
#     file = st.file_uploader("Food photo", type=["jpg", "jpeg", "png"],
#                             label_visibility="collapsed")
#     if file:
#         img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
#         st.image(img, width=420)

# with right:
#     st.subheader("2. Check the result")
#     if not file:
#         st.info("Your result will appear here.")
#     else:
#         x = tf.image.resize(np.array(img), (224, 224))[None]  # same as training
#         probs = model.predict(x, verbose=0)[0]
#         top = [names[i] for i in probs.argsort()[::-1][:3]]

#         with st.container(border=True):
#             for n in top:
#                 p = float(probs[names.index(n)])
#                 st.progress(p, text=f"{pretty(n)}: {p:.0%}")

#         food = st.selectbox("Which food is it?",
#                             top + [n for n in names if n not in top],
#                             format_func=pretty)
#         grams = st.number_input("Portion (grams)", 10, 2000,
#                                 int(table.loc[food, "default_serving_g"]),
#                                 step=10, key=food)
#         kcal = table.loc[food, "kcal_per_100g"] * grams / 100
#         st.metric("Estimated calories", f"{kcal:.0f} kcal")

#         if st.button("➕ Add to today's log", type="primary"):
#             log.append({"Food": pretty(food), "Grams": grams, "Calories": round(kcal)})
#             st.toast("Added to log")

# # Background: the uploaded photo, else background.jpg if you add one
# if file:
#     set_background(img)
# elif os.path.exists("background.jpg"):
#     set_background(Image.open("background.jpg").convert("RGB"))
# else:
#     set_background()

# st.divider()
# st.subheader("Today's log")
# if log:
#     st.dataframe(pd.DataFrame(log), hide_index=True)
#     st.metric("Total today", f"{sum(r['Calories'] for r in log)} kcal")
#     if st.button("Clear log"):
#         log.clear()
#         st.rerun()
# else:
#     st.caption("Nothing added yet.")

import base64
import io
import json
import os
import random

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageFilter, ImageOps

st.set_page_config(page_title="Food Calorie Estimator", page_icon="🍽️", layout="wide")


@st.cache_resource
def load_model():
    with open("class_names.json") as f:
        names = json.load(f)
    return tf.keras.models.load_model("food_model.keras"), names


def pretty(name):
    return name.replace("_", " ").title()


QUOTES = [
    "Every plate tells a story. Know what yours is saying.",
    "Food is more than numbers. Enjoy it, and understand it.",
    "Small choices, made daily, become a way of life.",
    "Eat with curiosity, not with guilt.",
    "Good food feeds the body. Shared food feeds the heart.",
]


def set_background(image=None):
    css = "linear-gradient(135deg, #2b1a10, #171614 55%, #10241c)"
    if image is not None:
        small = image.copy()
        small.thumbnail((900, 900))
        small = small.filter(ImageFilter.GaussianBlur(12))
        buf = io.BytesIO()
        small.save(buf, "JPEG")
        data = base64.b64encode(buf.getvalue()).decode()
        css = ("linear-gradient(rgba(14,14,14,.82), rgba(14,14,14,.82)), "
               f"url(data:image/jpeg;base64,{data})")
    st.markdown(f"""<style>
    .stApp {{background: {css}; background-size: cover;
             background-attachment: fixed;}}
    header[data-testid="stHeader"] {{background: transparent;}}
    </style>""", unsafe_allow_html=True)


model, names = load_model()
table = pd.read_csv("calories.csv").set_index("food_name")
log = st.session_state.setdefault("log", [])

with st.sidebar:
    st.header("Supported foods")
    st.markdown("\n".join(f"- {pretty(n)}" for n in names))
    st.info("Calories are estimates. Use one food per photo.")

st.title("🍽️ Food Calorie Estimator")
st.write("Upload a food photo, confirm the dish and enter the portion.")
quote = st.session_state.setdefault("quote", random.choice(QUOTES))
st.markdown(f"> ✨ *{quote}*")

left, right = st.columns(2, gap="large")

with left:
    st.subheader("1. Upload a photo")
    file = st.file_uploader("Food photo", type=["jpg", "jpeg", "png"],
                            label_visibility="collapsed")
    if file:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        st.image(img, width=420)

with right:
    st.subheader("2. Check the result")
    if not file:
        st.info("Your result will appear here.")
    else:
        x = tf.image.resize(np.array(img), (224, 224))[None]  # same as training
        probs = model.predict(x, verbose=0)[0]
        top = [names[i] for i in probs.argsort()[::-1][:3]]

        with st.container(border=True):
            for n in top:
                p = float(probs[names.index(n)])
                st.progress(p, text=f"{pretty(n)}: {p:.0%}")

        food = st.selectbox("Which food is it?",
                            top + [n for n in names if n not in top],
                            format_func=pretty)
        sizes = {"Small": 0.7, "Medium": 1.0, "Large": 1.4}
        size = st.radio("Portion size", list(sizes) + ["I know the grams"],
                        index=1, horizontal=True)
        default = int(table.loc[food, "default_serving_g"])
        if size in sizes:
            grams = round(default * sizes[size])
            st.caption(f"Assumed weight: about {grams} g")
        else:
            grams = st.number_input("Portion (grams)", 10, 2000, default,
                                    step=10, key=food)
        kcal = table.loc[food, "kcal_per_100g"] * grams / 100
        st.metric("Estimated calories", f"{kcal:.0f} kcal")

        if st.button("➕ Add to today's log", type="primary"):
            log.append({"Food": pretty(food), "Grams": grams, "Calories": round(kcal)})
            st.toast("Added to log")

# Background: the uploaded photo, else background.jpg if you add one
if file:
    set_background(img)
elif os.path.exists("background.jpg"):
    set_background(Image.open("background.jpg").convert("RGB"))
else:
    set_background()

st.divider()
st.subheader("Today's log")
if log:
    st.dataframe(pd.DataFrame(log), hide_index=True)
    st.metric("Total today", f"{sum(r['Calories'] for r in log)} kcal")
    if st.button("Clear log"):
        log.clear()
        st.rerun()
else:
    st.caption("Nothing added yet.")