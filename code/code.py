from ultralytics import YOLO
import datetime
import os
import pandas
from pathlib import Path

CURR_WD = "/csse/users/tda93/Desktop/biofouling_project/"

TIME = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
MODEL = YOLO(f"{CURR_WD}/data/model/best.pt")
TEST_IMGS = f"{CURR_WD}/data/biofouling/images"
IMGS_DIR = f"{CURR_WD}/output/imgs"
RES_DIR = f"{CURR_WD}/output/boxes/{TIME}.csv"
AREA_DIR = f"{CURR_WD}/output/area/{TIME}.csv"
IMG_AREA = 1280 * 720

results_df = {
    "img": [],
    "class": [],
    "width": [],
    "height": [],
    "confidence": []
}

def test_model(results_df):
    results = MODEL.predict(
        source = TEST_IMGS,
        save = True,
        project = IMGS_DIR,
        name = TIME
    )

    names_dict = results[0].names

    for result in results:
        img = Path(result.path).name

        for box in result.boxes:
            confidence = box.conf[0].item()
            bio_class_id = int(box.cls[0])
            bio_class = result.names[bio_class_id]
            _, _, width, height = box.xywh[0].tolist()

            results_df["img"].append(img)
            results_df["width"].append(width)
            results_df["height"].append(height)
            results_df["confidence"].append(confidence)
            results_df["class"].append(bio_class)

    return results_df, names_dict


def make_area_dict(names_dict):
    area_dict = {
        "img": []
    }

    for _, item in names_dict.items():
        area_dict[item] = []

    return area_dict


def make_perc_csv(results_df, area_dict):
    curr_img_dict = {}
    results_df["next_img"] = results_df["img"].shift(-1)

    for key, _ in area_dict.items():
        if key != 'img':
            curr_img_dict[key] = 0
        
    for index, row in results_df.iterrows():  
        area_perc = round(int(row['width']) * int(row['height']))/IMG_AREA
        curr_img_dict[row['class']] += area_perc

        if row['next_img'] != row['img']:
            for key, item in area_dict.items():
                if key != 'img':
                    item.append(curr_img_dict[key])
                else:
                    item.append(row['img'])

            for key, _ in area_dict.items():
                if key != 'img':
                    curr_img_dict[key] = 0


    return area_dict

results_df, names_dict = test_model(results_df)
results_df = pandas.DataFrame(results_df)
results_df.to_csv(RES_DIR, index=False)

area_dict = make_area_dict(names_dict)

results_df = pandas.read_csv(RES_DIR)
area_dict = pandas.DataFrame(make_perc_csv(results_df, area_dict))
area_dict.to_csv(AREA_DIR, index=False)