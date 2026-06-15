import matplotlib.pyplot as plt 
import pandas as pd
import seaborn as sb
from collections import Counter 
from train import TRAIN_DIR ,VALIDATION_DIR

def distribution(train_dir ,valid_dir):
    records = []

    for split_name ,directory in [
        ("Training" ,train_dir) ,
        ("Validation" ,valid_dir)
    ]:
        for class_dir in directory.iterdir():
            if class_dir.is_dir():
                image_count = len(list(class_dir.glob("*.*")))

                records.append({
                    "Room":class_dir.name ,
                    "Images":image_count ,
                    "Dataset":split_name
                })

    df = pd.DataFrame(records)
    sb.set_theme(style="darkgrid")
    plt.figure(figsize=(12 ,7))
    axis = sb.barplot(
        data=df ,
        x="Room" ,
        y="Images",
        hue="Dataset",
        palette={
            "Training":"#277DF5" ,
            "Validation":"#224B78"
        }
    )

    axis.set_facecolor("#E5E7EB")
    plt.gcf().set_facecolor("#D1D5DB")

    plt.title("Training and Validation Data Distribution" ,fontsize=16)
    plt.xlabel("Room Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()


distribution(TRAIN_DIR ,VALIDATION_DIR)